import argparse, sys, os, math, re, glob
from typing import *
import bpy
from mathutils import Vector, Matrix
import numpy as np
import json
import glob


"""=============== BLENDER ==============="""

IMPORT_FUNCTIONS: Dict[str, Callable] = {
    "obj": bpy.ops.import_scene.obj,
    "glb": bpy.ops.import_scene.gltf,
    "gltf": bpy.ops.import_scene.gltf,
    "usd": bpy.ops.wm.usd_import,
    "fbx": bpy.ops.import_scene.fbx,
    "stl": bpy.ops.import_mesh.stl,
    "usda": bpy.ops.wm.usd_import,
    "usdc": bpy.ops.wm.usd_import,
    "dae": bpy.ops.wm.collada_import,
    "ply": bpy.ops.import_mesh.ply,
    "abc": bpy.ops.wm.alembic_import,
    "blend": bpy.ops.wm.append,
}

EXT = {
    'PNG': 'png',
    'JPEG': 'jpg',
    'OPEN_EXR': 'exr',
    'TIFF': 'tiff',
    'BMP': 'bmp',
    'HDR': 'hdr',
    'TARGA': 'tga'
}


# Blender's glTF importer converts glTF's +Y-up coordinates into Blender's
# +Z-up coordinates.  PartNeXt/PartVerseXL mesh dumps are produced with
# trimesh and retain the numeric glTF frame, so rendering those GLBs directly
# otherwise pairs a rotated image with an unrotated training target.
OBJECT_AXIS_TRANSFORMS = {
    'identity': Matrix.Identity(4),
    # Inverse of glTF -> Blender: (x, y, z) -> (x, -z, y).
    # Applied to imported Blender-world vertices, this restores the numeric
    # glTF/TRELLIS frame: (x_b, y_b, z_b) -> (x_b, z_b, -y_b).
    'blender_to_gltf_y_up': Matrix((
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )),
}


_RENDER_SESSION_KEY = None


def init_render(engine='CYCLES', resolution=512, persistent_data=False):
    """Optionally reuse the render session without changing quality settings.

    Reassigning render.engine, even to the same value, frees Cycles' session in
    Blender 3.0.1. Keep initialization once per scene/engine/resolution when
    explicitly requested; mesh, camera and light updates still happen normally.
    """
    global _RENDER_SESSION_KEY
    scene = bpy.context.scene
    key = (scene.as_pointer(), engine, resolution)
    if (persistent_data and _RENDER_SESSION_KEY == key
            and scene.render.engine == engine
            and scene.render.resolution_x == resolution
            and scene.render.resolution_y == resolution):
        scene.render.use_persistent_data = True
        return
    # A failed initialization must never leave a reusable cache marker.
    _RENDER_SESSION_KEY = None
    bpy.context.scene.render.engine = engine
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.resolution_percentage = 100
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.context.scene.render.image_settings.color_mode = 'RGBA'
    bpy.context.scene.render.film_transparent = True
    
    cycles = bpy.context.scene.cycles
    cycles.device = 'GPU'
    cycles.samples = 32

    # Cycles 5.x removed filter_type/filter_width from CyclesRenderSettings;
    # filter_size remains on RenderSettings.  Keep the old assignments when an
    # older Blender exposes them so existing dataset runs remain unchanged.
    if hasattr(cycles, 'filter_type'):
        cycles.filter_type = 'BOX'
    if hasattr(cycles, 'filter_width'):
        cycles.filter_width = 1
    if hasattr(bpy.context.scene.render, 'filter_size'):
        bpy.context.scene.render.filter_size = 1

    cycles.diffuse_bounces = 1
    cycles.glossy_bounces = 1
    cycles.transparent_max_bounces = 3
    cycles.transmission_bounces = 3
    cycles.use_denoising = True
        
    bpy.context.preferences.addons['cycles'].preferences.get_devices()
    bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'
    scene.render.use_persistent_data = persistent_data
    if persistent_data:
        _RENDER_SESSION_KEY = key
    

def init_scene() -> None:
    """Resets the scene to a clean state.

    Returns:
        None
    """
    # delete everything
    for obj in bpy.data.objects:
        bpy.data.objects.remove(obj, do_unlink=True)

    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)

    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)

    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)
        

def init_camera():
    cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.sensor_height = cam.data.sensor_width = 32
    cam_constraint = cam.constraints.new(type='TRACK_TO')
    cam_constraint.track_axis = 'TRACK_NEGATIVE_Z'
    cam_constraint.up_axis = 'UP_Y'
    cam_empty = bpy.data.objects.new("Empty", None)
    cam_empty.location = (0, 0, 0)
    bpy.context.scene.collection.objects.link(cam_empty)
    cam_constraint.target = cam_empty
    return cam


def set_camera_from_pose(cam, view):
    """Set an explicit Blender camera-to-world pose.

    ``position``, ``look_at``, and ``up_direction`` must already be expressed
    in Blender's normalized scene coordinates.  Blender cameras look along
    local -Z with local +Y as image up.
    """
    position = np.asarray(view['position'], dtype=np.float64)
    look_at = np.asarray(view['look_at'], dtype=np.float64)
    requested_up = np.asarray(view['up_direction'], dtype=np.float64)
    if position.shape != (3,) or look_at.shape != (3,) or requested_up.shape != (3,):
        raise ValueError('explicit camera position/look_at/up_direction must be 3-vectors')
    if not np.isfinite(np.concatenate([position, look_at, requested_up])).all():
        raise ValueError('explicit camera pose contains non-finite values')

    forward = look_at - position
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm <= 1e-12:
        raise ValueError('explicit camera position and look_at coincide')
    forward /= forward_norm

    image_up = requested_up - forward * float(np.dot(requested_up, forward))
    up_norm = float(np.linalg.norm(image_up))
    if up_norm <= 1e-12:
        raise ValueError('explicit camera up direction is parallel to its viewing direction')
    image_up /= up_norm
    image_right = np.cross(forward, image_up)
    image_right /= np.linalg.norm(image_right)
    image_up = np.cross(image_right, forward)
    image_up /= np.linalg.norm(image_up)

    # Columns are Blender camera-local +X (image right), +Y (image up), and
    # +Z (opposite the viewing direction), expressed in world coordinates.
    rotation = np.column_stack([image_right, image_up, -forward])
    matrix_world = Matrix(rotation.tolist()).to_4x4()
    matrix_world.translation = Vector(position.tolist())
    cam.constraints.clear()
    cam.matrix_world = matrix_world
    return (position - look_at) / forward_norm


def init_uniform_lighting():
    # Clear existing lights
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()
    
    # Create environment light
    if bpy.context.scene.world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    else:
        world = bpy.context.scene.world
        
    # Enabling nodes
    world.use_nodes = True
    node_tree = world.node_tree
    nodes = node_tree.nodes
    links = node_tree.links
    
    # Remove default nodes
    for node in nodes:
        nodes.remove(node)

    # Create background node
    bg_node = nodes.new(type="ShaderNodeBackground")
    bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_node.inputs["Strength"].default_value = 1.0
    output_node = nodes.new(type="ShaderNodeOutputWorld")
    links.new(bg_node.outputs["Background"], output_node.inputs["Surface"])


def init_random_lighting(camera_dir: np.ndarray) -> None:
    # Clear existing lights
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()
    
    # Create environment light
    if bpy.context.scene.world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    else:
        world = bpy.context.scene.world
        
    # Enabling nodes
    world.use_nodes = True
    node_tree = world.node_tree
    nodes = node_tree.nodes
    links = node_tree.links
    
    # Remove default nodes
    for node in nodes:
        nodes.remove(node)
    
    # Random place lights
    num_lights = np.random.randint(1, 4)
    total_strength = 1.5
    for i in range(num_lights):
        new_light = bpy.data.objects.new(f"Light_{i}", bpy.data.lights.new(f"Light_{i}", type="POINT"))
        bpy.context.collection.objects.link(new_light)
        
        new_light_distance = 1 / np.random.uniform(1/100, 1/10)
        new_light_dir = np.random.randn(3)
        new_light_dir[2] += 0.6
        new_light_dir = new_light_dir / np.linalg.norm(new_light_dir)
        new_light_location = new_light_dir * new_light_distance
        new_light_camera_strength_ratio = max(np.sum(camera_dir * new_light_dir) * 0.5 + 0.5, 0)
        new_light_max_energy = total_strength / (np.sum(camera_dir * new_light_dir) * 0.45 + 0.55)
        new_light_strength = np.sqrt(np.random.uniform(0.01, 1)) * new_light_max_energy
        new_light_camera_strength = new_light_camera_strength_ratio * new_light_strength
        total_strength -= new_light_camera_strength
        
        new_light.location = (new_light_location[0], new_light_location[1], new_light_location[2])
        new_light.data.color = (1.0, 1.0, 1.0)
        new_light.data.energy = new_light_strength * new_light_distance**2 * 31.4
        new_light.data.shadow_soft_size = np.random.uniform(0.1, 0.1 * new_light_distance)
        
    # Create background node
    bg_node = nodes.new(type="ShaderNodeBackground")
    bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_node.inputs["Strength"].default_value = total_strength
    output_node = nodes.new(type="ShaderNodeOutputWorld")
    links.new(bg_node.outputs["Background"], output_node.inputs["Surface"])


def load_object(object_path: str) -> None:
    """Loads a model with a supported file extension into the scene.

    Args:
        object_path (str): Path to the model file.

    Raises:
        ValueError: If the file extension is not supported.

    Returns:
        None
    """
    file_extension = object_path.split(".")[-1].lower()
    if file_extension is None:
        raise ValueError(f"Unsupported file type: {object_path}")

    if file_extension == "usdz":
        # install usdz io package
        dirname = os.path.dirname(os.path.realpath(__file__))
        usdz_package = os.path.join(dirname, "io_scene_usdz.zip")
        bpy.ops.preferences.addon_install(filepath=usdz_package)
        # enable it
        addon_name = "io_scene_usdz"
        bpy.ops.preferences.addon_enable(module=addon_name)
        # import the usdz
        from io_scene_usdz.import_usdz import import_usdz

        import_usdz(context, filepath=object_path, materials=True, animations=True)
        return None

    # load from existing import functions
    import_function = IMPORT_FUNCTIONS[file_extension]

    print(f"Loading object from {object_path}")
    if file_extension == "blend":
        import_function(directory=object_path, link=False)
    elif file_extension in {"glb", "gltf"}:
        import_function(filepath=object_path, merge_vertices=True, import_shading='NORMALS')
    else:
        import_function(filepath=object_path)


def apply_object_axis_transform(name: str) -> None:
    """Apply a world-space basis correction to every imported root object.

    Transforming roots preserves the imported hierarchy, materials, textures,
    and animations.  This must run before ``normalize_scene`` so normalization
    is measured in the corrected training-target frame.
    """
    transform = OBJECT_AXIS_TRANSFORMS[name]
    if name == 'identity':
        return
    roots = [obj for obj in bpy.context.scene.objects if obj.parent is None]
    if not roots:
        raise RuntimeError('no imported root objects to axis-transform')
    for obj in roots:
        obj.matrix_world = transform @ obj.matrix_world
    bpy.context.view_layer.update()
        

def delete_invisible_objects() -> None:
    """Deletes all invisible objects in the scene.

    Returns:
        None
    """
    # bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.hide_viewport or obj.hide_render:
            obj.hide_viewport = False
            obj.hide_render = False
            obj.hide_select = False
            obj.select_set(True)
    bpy.ops.object.delete()

    # Delete invisible collections
    invisible_collections = [col for col in bpy.data.collections if col.hide_viewport]
    for col in invisible_collections:
        bpy.data.collections.remove(col)


def unhide_all_objects() -> None:
    """Unhides all objects in the scene.

    Returns:
        None
    """
    for obj in bpy.context.scene.objects:
        obj.hide_set(False)
        
        
def convert_to_meshes() -> None:
    """Converts all objects in the scene to meshes.

    Returns:
        None
    """
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"][0]
    for obj in bpy.context.scene.objects:
        obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    
        
def triangulate_meshes() -> None:
    """Triangulates all meshes in the scene.

    Returns:
        None
    """
    bpy.ops.object.select_all(action="DESELECT")
    objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    bpy.context.view_layer.objects.active = objs[0]
    for obj in objs:
        obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    

def scene_bbox() -> Tuple[Vector, Vector]:
    """Returns the bounding box of the scene.

    Taken from Shap-E rendering script
    (https://github.com/openai/shap-e/blob/main/shap_e/rendering/blender/blender_script.py#L68-L82)

    Returns:
        Tuple[Vector, Vector]: The minimum and maximum coordinates of the bounding box.
    """
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    scene_meshes = [obj for obj in bpy.context.scene.objects.values() if isinstance(obj.data, bpy.types.Mesh)]
    for obj in scene_meshes:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene() -> Tuple[float, Vector]:
    """Normalizes the scene by scaling and translating it to fit in a unit cube centered
    at the origin.

    Mostly taken from the Point-E / Shap-E rendering script
    (https://github.com/openai/point-e/blob/main/point_e/evals/scripts/blender_script.py#L97-L112),
    but fix for multiple root objects: (see bug report here:
    https://github.com/openai/shap-e/pull/60).

    Returns:
        Tuple[float, Vector]: The scale factor and the offset applied to the scene.
    """
    scene_root_objects = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]
    if len(scene_root_objects) > 1:
        # create an empty object to be used as a parent for all root objects
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)

        # parent all root objects to the empty object
        for obj in scene_root_objects:
            obj.parent = scene
    else:
        scene = scene_root_objects[0]

    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    scene.scale = scene.scale * scale

    # Apply scale to matrix_world.
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    scene.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")
    
    return scale, offset


def get_transform_matrix(obj: bpy.types.Object) -> list:
    pos, rt, _ = obj.matrix_world.decompose()
    rt = rt.to_matrix()
    matrix = []
    for ii in range(3):
        a = []
        for jj in range(3):
            a.append(rt[ii][jj])
        a.append(pos[ii])
        matrix.append(a)
    matrix.append([0, 0, 0, 1])
    return matrix


def main(arg):
    # Optional deterministic lighting for evaluation renders.  The original
    # data-toolkit caller does not pass this flag, so its behavior is unchanged.
    if arg.seed is not None:
        np.random.seed(arg.seed)

    if arg.object.endswith(".blend"):
        delete_invisible_objects()
    else:
        init_scene()
        load_object(arg.object)
    apply_object_axis_transform(arg.object_axis_transform)
    print('[INFO] Scene initialized.')
    
    # normalize scene
    scale, offset = normalize_scene()
    print('[INFO] Scene normalized.')
    
    # Initialize camera and lighting
    cam = init_camera()
    init_uniform_lighting()
    print('[INFO] Camera and lighting initialized.')
        
    # ============= Render conditional views =============
    init_render(engine=arg.engine, resolution=arg.cond_resolution,
                persistent_data=getattr(arg, 'persistent_data', False))
    # Create a list of views
    to_export = {
        "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        "scale": scale,
        "offset": [offset.x, offset.y, offset.z],
        "object_axis_transform": arg.object_axis_transform,
        "object_axis_transform_matrix": [
            list(row) for row in OBJECT_AXIS_TRANSFORMS[arg.object_axis_transform]
        ],
        "frames": []
    }
    views = json.loads(arg.cond_views)
    for i, view in enumerate(views):
        explicit_pose = all(
            key in view for key in ('position', 'look_at', 'up_direction')
        )
        if explicit_pose:
            cam_dir = set_camera_from_pose(cam, view)
        else:
            cam_dir = np.array([
                np.cos(view['yaw']) * np.cos(view['pitch']),
                np.sin(view['yaw']) * np.cos(view['pitch']),
                np.sin(view['pitch'])
            ])
        init_random_lighting(cam_dir)
        if not explicit_pose:
            cam.location = (
                view['radius'] * cam_dir[0],
                view['radius'] * cam_dir[1],
                view['radius'] * cam_dir[2]
            )
        cam.data.lens = 16 / np.tan(view['fov'] / 2)
        
        bpy.context.scene.render.filepath = os.path.join(arg.cond_output_folder, f'{i:03d}.png')
            
        # Render the scene
        bpy.ops.render.render(write_still=True)
        bpy.context.view_layer.update()
            
        # Save camera parameters
        metadata = {
            "file_path": f'{i:03d}.png',
            "camera_angle_x": view['fov'],
            "transform_matrix": get_transform_matrix(cam)
        }
        to_export["frames"].append(metadata)
    
    # Save the camera parameters
    with open(os.path.join(arg.cond_output_folder, 'transforms.json'), 'w') as f:
        json.dump(to_export, f, indent=4)

        


# ---------------- option-A prototype: numpy PLY fast path ----------------
# Mirrors io_mesh_ply's construction exactly (no normals, no use_smooth, no
# EEKADOODLE reorder -- that branch only triggers with UVs/vertex colors).
# Any header we do not recognise falls back to the stock addon.
_PLY_FAST_STATS = {'fast': 0, 'fallback': 0}


def _fast_ply_import(filepath=None, **kwargs):
    import time as _time
    import numpy as _np
    t0 = _time.time()
    try:
        v, fa = _parse_trimesh_ply(filepath)
    except _PlyUnsupported as why:
        _PLY_FAST_STATS['fallback'] += 1
        print(f'[fast-ply] fallback to addon ({why})', flush=True)
        return bpy.ops.import_mesh.ply(filepath=filepath)

    nv, nf = len(v), len(fa)
    name = bpy.path.display_name_from_filepath(filepath)
    mesh = bpy.data.meshes.new(name=name)
    mesh.vertices.add(nv)
    mesh.vertices.foreach_set('co', v.reshape(-1))
    mesh.loops.add(nf * 3)
    mesh.polygons.add(nf)
    mesh.loops.foreach_set('vertex_index', fa.reshape(-1))
    mesh.polygons.foreach_set('loop_start', _np.arange(0, nf * 3, 3, dtype=_np.int32))
    mesh.polygons.foreach_set('loop_total', _np.full(nf, 3, dtype=_np.int32))
    mesh.update()

    # validate() costs 0.7-2.0s and was a no-op on every asset measured; run it
    # only when the cheap numpy guard says the topology is actually suspect.
    suspect = bool(fa.max() >= nv or fa.min() < 0
                   or (fa[:, 0] == fa[:, 1]).any()
                   or (fa[:, 1] == fa[:, 2]).any()
                   or (fa[:, 0] == fa[:, 2]).any())
    if suspect:
        print('[fast-ply] suspect topology -> validate()', flush=True)
        mesh.validate(verbose=False)

    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    _PLY_FAST_STATS['fast'] += 1
    print('\nSuccessfully imported %r in %.3f sec' % (filepath, _time.time() - t0), flush=True)
    return {'FINISHED'}


class _PlyUnsupported(Exception):
    pass


def _parse_trimesh_ply(path):
    """Parse the exact layout trimesh writes: binary LE, float32 xyz, uchar/int tris."""
    import numpy as _np
    with open(path, 'rb') as handle:
        header = b''
        while True:
            line = handle.readline()
            if not line:
                raise _PlyUnsupported('no end_header')
            header += line
            if line.strip() == b'end_header':
                break
            if len(header) > 65536:
                raise _PlyUnsupported('header too large')
        lines = [l.strip() for l in header.decode('ascii', 'replace').splitlines()]
        if not lines or lines[0] != 'ply':
            raise _PlyUnsupported('not ply')
        if 'format binary_little_endian 1.0' not in lines:
            raise _PlyUnsupported('not binary_little_endian')
        body = [l for l in lines[1:] if l and not l.startswith('comment')
                and not l.startswith('format') and l != 'end_header']
        expected = ['element vertex', 'property float x', 'property float y',
                    'property float z', 'element face',
                    'property list uchar int vertex_indices']
        if len(body) != len(expected):
            raise _PlyUnsupported(f'unexpected element layout: {body}')
        for got, want in zip(body, expected):
            if not got.startswith(want):
                raise _PlyUnsupported(f'unexpected property {got!r}')
        nv = int(body[0].split()[-1])
        nf = int(body[4].split()[-1])
        vbuf = handle.read(nv * 12)
        if len(vbuf) != nv * 12:
            raise _PlyUnsupported('truncated vertex block')
        v = _np.frombuffer(vbuf, dtype='<f4').reshape(nv, 3)
        fbuf = handle.read(nf * 13)
        if len(fbuf) != nf * 13 or handle.read(1):
            raise _PlyUnsupported('face block is not all triangles')
        rec = _np.frombuffer(fbuf, dtype=_np.dtype([('n', 'u1'), ('i', '<i4', 3)]))
        if not (rec['n'] == 3).all():
            raise _PlyUnsupported('non-triangle face found')
        return v, _np.ascontiguousarray(rec['i'])


IMPORT_FUNCTIONS['ply'] = _fast_ply_import


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Renders given obj file by rotation a camera around it.')
    parser.add_argument('--object', type=str, help='Path to the 3D model file to be rendered.')
    parser.add_argument('--cond_views', type=str, help='JSON string of views. Contains a list of {yaw, pitch, radius, fov} object.')
    parser.add_argument('--cond_output_folder', type=str, default='/tmp', help='The path the output will be dumped to.')
    parser.add_argument('--cond_resolution', type=int, default=1024, help='Resolution of the conditional images.')
    parser.add_argument('--engine', type=str, default='CYCLES', help='Blender internal engine for rendering. E.g. CYCLES, BLENDER_EEVEE, ...')
    parser.add_argument('--seed', type=int, default=None, help='Optional NumPy seed for deterministic lighting.')
    parser.add_argument('--persistent_data', action='store_true',
                        help='Reuse Cycles initialization and render data across views/assets; quality is unchanged.')
    parser.add_argument(
        '--object_axis_transform',
        choices=tuple(OBJECT_AXIS_TRANSFORMS),
        default='identity',
        help='World-space correction applied after import and before normalization.',
    )
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    main(args)
    
