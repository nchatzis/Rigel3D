from typing import *
import numpy as np
import torch
import utils3d
import nvdiffrast.torch as dr
from tqdm import tqdm
import trimesh
import trimesh.visual
import xatlas
import pyvista as pv
from pymeshfix import _meshfix
import igraph
import cv2
from .random_utils import sphere_hammersley_sequence


@torch.no_grad()
def _fill_holes(
    verts,
    faces,
    max_hole_size=0.04,
    max_hole_nbe=32,
    resolution=128,
    num_views=500,
    debug=False,
    verbose=False
):
    """
    Rasterize a mesh from multiple views and remove invisible faces.
    Also includes postprocessing to:
        1. Remove connected components that are have low visibility.
        2. Mincut to remove faces at the inner side of the mesh connected to the outer side with a small hole.

    Args:
        verts (torch.Tensor): Vertices of the mesh. Shape (V, 3).
        faces (torch.Tensor): Faces of the mesh. Shape (F, 3).
        max_hole_size (float): Maximum area of a hole to fill.
        resolution (int): Resolution of the rasterization.
        num_views (int): Number of views to rasterize the mesh.
        verbose (bool): Whether to print progress.
    """
    # Construct cameras
    yaws = []
    pitchs = []
    for i in range(num_views):
        y, p = sphere_hammersley_sequence(i, num_views)
        yaws.append(y)
        pitchs.append(p)
    yaws = torch.tensor(yaws).cuda()
    pitchs = torch.tensor(pitchs).cuda()
    radius = 2.0
    fov = torch.deg2rad(torch.tensor(40)).cuda()
    projection = utils3d.torch.perspective_from_fov_xy(fov, fov, 1, 3)
    views = []
    for (yaw, pitch) in zip(yaws, pitchs):
        orig = torch.tensor([
            torch.sin(yaw) * torch.cos(pitch),
            torch.cos(yaw) * torch.cos(pitch),
            torch.sin(pitch),
        ]).cuda().float() * radius
        view = utils3d.torch.view_look_at(orig, torch.tensor([0, 0, 0]).float().cuda(), torch.tensor([0, 0, 1]).float().cuda())
        views.append(view)
    views = torch.stack(views, dim=0)

    # Rasterize
    visblity = torch.zeros(faces.shape[0], dtype=torch.int32, device=verts.device)
    rastctx = utils3d.torch.RastContext(backend='cuda')
    for i in tqdm(range(views.shape[0]), total=views.shape[0], disable=not verbose, desc='Rasterizing'):
        view = views[i]
        buffers = utils3d.torch.rasterize_triangle_faces(
            rastctx, verts[None], faces, resolution, resolution, view=view, projection=projection
        )
        face_id = buffers['face_id'][0][buffers['mask'][0] > 0.95] - 1
        face_id = torch.unique(face_id).long()
        visblity[face_id] += 1
    visblity = visblity.float() / num_views

    # Mincut
    ## construct outer faces
    edges, face2edge, edge_degrees = utils3d.torch.compute_edges(faces)
    boundary_edge_indices = torch.nonzero(edge_degrees == 1).reshape(-1)
    connected_components = utils3d.torch.compute_connected_components(faces, edges, face2edge)
    outer_face_indices = torch.zeros(faces.shape[0], dtype=torch.bool, device=faces.device)
    for i in range(len(connected_components)):
        outer_face_indices[connected_components[i]] = visblity[connected_components[i]] > min(max(visblity[connected_components[i]].quantile(0.75).item(), 0.25), 0.5)
    outer_face_indices = outer_face_indices.nonzero().reshape(-1)

    ## construct inner faces
    inner_face_indices = torch.nonzero(visblity == 0).reshape(-1)
    if verbose:
        tqdm.write(f'Found {inner_face_indices.shape[0]} invisible faces')
    if inner_face_indices.shape[0] == 0:
        return verts, faces

    ## Construct dual graph (faces as nodes, edges as edges)
    dual_edges, dual_edge2edge = utils3d.torch.compute_dual_graph(face2edge)
    dual_edge2edge = edges[dual_edge2edge]
    dual_edges_weights = torch.norm(verts[dual_edge2edge[:, 0]] - verts[dual_edge2edge[:, 1]], dim=1)
    if verbose:
        tqdm.write(f'Dual graph: {dual_edges.shape[0]} edges')

    ## solve mincut problem
    ### construct main graph
    g = igraph.Graph()
    g.add_vertices(faces.shape[0])
    g.add_edges(dual_edges.cpu().numpy())
    g.es['weight'] = dual_edges_weights.cpu().numpy()

    ### source and target
    g.add_vertex('s')
    g.add_vertex('t')

    ### connect invisible faces to source
    g.add_edges([(f, 's') for f in inner_face_indices], attributes={'weight': torch.ones(inner_face_indices.shape[0], dtype=torch.float32).cpu().numpy()})

    ### connect outer faces to target
    g.add_edges([(f, 't') for f in outer_face_indices], attributes={'weight': torch.ones(outer_face_indices.shape[0], dtype=torch.float32).cpu().numpy()})

    ### solve mincut
    cut = g.mincut('s', 't', (np.array(g.es['weight']) * 1000).tolist())
    remove_face_indices = torch.tensor([v for v in cut.partition[0] if v < faces.shape[0]], dtype=torch.long, device=faces.device)
    if verbose:
        tqdm.write(f'Mincut solved, start checking the cut')

    ### check if the cut is valid with each connected component
    to_remove_cc = utils3d.torch.compute_connected_components(faces[remove_face_indices])
    if debug:
        tqdm.write(f'Number of connected components of the cut: {len(to_remove_cc)}')
    valid_remove_cc = []
    cutting_edges = []
    for cc in to_remove_cc:
        #### check if the connected component has low visibility
        visblity_median = visblity[remove_face_indices[cc]].median()
        if debug:
            tqdm.write(f'visblity_median: {visblity_median}')
        if visblity_median > 0.25:
            continue

        #### check if the cuting loop is small enough
        cc_edge_indices, cc_edges_degree = torch.unique(face2edge[remove_face_indices[cc]], return_counts=True)
        cc_boundary_edge_indices = cc_edge_indices[cc_edges_degree == 1]
        cc_new_boundary_edge_indices = cc_boundary_edge_indices[~torch.isin(cc_boundary_edge_indices, boundary_edge_indices)]
        if len(cc_new_boundary_edge_indices) > 0:
            cc_new_boundary_edge_cc = utils3d.torch.compute_edge_connected_components(edges[cc_new_boundary_edge_indices])
            cc_new_boundary_edges_cc_center = [verts[edges[cc_new_boundary_edge_indices[edge_cc]]].mean(dim=1).mean(dim=0) for edge_cc in cc_new_boundary_edge_cc]
            cc_new_boundary_edges_cc_area = []
            for i, edge_cc in enumerate(cc_new_boundary_edge_cc):
                _e1 = verts[edges[cc_new_boundary_edge_indices[edge_cc]][:, 0]] - cc_new_boundary_edges_cc_center[i]
                _e2 = verts[edges[cc_new_boundary_edge_indices[edge_cc]][:, 1]] - cc_new_boundary_edges_cc_center[i]
                cc_new_boundary_edges_cc_area.append(torch.norm(torch.cross(_e1, _e2, dim=-1), dim=1).sum() * 0.5)
            if debug:
                cutting_edges.append(cc_new_boundary_edge_indices)
                tqdm.write(f'Area of the cutting loop: {cc_new_boundary_edges_cc_area}')
            if any([l > max_hole_size for l in cc_new_boundary_edges_cc_area]):
                continue

        valid_remove_cc.append(cc)

    if debug:
        face_v = verts[faces].mean(dim=1).cpu().numpy()
        vis_dual_edges = dual_edges.cpu().numpy()
        vis_colors = np.zeros((faces.shape[0], 3), dtype=np.uint8)
        vis_colors[inner_face_indices.cpu().numpy()] = [0, 0, 255]
        vis_colors[outer_face_indices.cpu().numpy()] = [0, 255, 0]
        vis_colors[remove_face_indices.cpu().numpy()] = [255, 0, 255]
        if len(valid_remove_cc) > 0:
            vis_colors[remove_face_indices[torch.cat(valid_remove_cc)].cpu().numpy()] = [255, 0, 0]
        utils3d.io.write_ply('dbg_dual.ply', face_v, edges=vis_dual_edges, vertex_colors=vis_colors)

        vis_verts = verts.cpu().numpy()
        vis_edges = edges[torch.cat(cutting_edges)].cpu().numpy()
        utils3d.io.write_ply('dbg_cut.ply', vis_verts, edges=vis_edges)


    if len(valid_remove_cc) > 0:
        remove_face_indices = remove_face_indices[torch.cat(valid_remove_cc)]
        mask = torch.ones(faces.shape[0], dtype=torch.bool, device=faces.device)
        mask[remove_face_indices] = 0
        faces = faces[mask]
        faces, verts = utils3d.torch.remove_unreferenced_vertices(faces, verts)
        if verbose:
            tqdm.write(f'Removed {(~mask).sum()} faces by mincut')
    else:
        if verbose:
            tqdm.write(f'Removed 0 faces by mincut')

    mesh = _meshfix.PyTMesh()
    mesh.load_array(verts.cpu().numpy(), faces.cpu().numpy())
    mesh.fill_small_boundaries(nbe=max_hole_nbe, refine=True)
    verts, faces = mesh.return_arrays()
    verts, faces = torch.tensor(verts, device='cuda', dtype=torch.float32), torch.tensor(faces, device='cuda', dtype=torch.int32)

    return verts, faces


def postprocess_mesh(
    vertices: np.array,
    faces: np.array,
    simplify: bool = True,
    simplify_ratio: float = 0.9,
    fill_holes: bool = True,
    fill_holes_max_hole_size: float = 0.04,
    fill_holes_max_hole_nbe: int = 32,
    fill_holes_resolution: int = 1024,
    fill_holes_num_views: int = 1000,
    debug: bool = False,
    verbose: bool = False,
):
    """
    Postprocess a mesh by simplifying, removing invisible faces, and removing isolated pieces.

    Args:
        vertices (np.array): Vertices of the mesh. Shape (V, 3).
        faces (np.array): Faces of the mesh. Shape (F, 3).
        simplify (bool): Whether to simplify the mesh, using quadric edge collapse.
        simplify_ratio (float): Ratio of faces to *remove* in simplification
            (pyvista's ``target_reduction``).
        fill_holes (bool): Whether to fill holes in the mesh.
        fill_holes_max_hole_size (float): Maximum area of a hole to fill.
        fill_holes_max_hole_nbe (int): Maximum number of boundary edges of a hole to fill.
        fill_holes_resolution (int): Resolution of the rasterization.
        fill_holes_num_views (int): Number of views to rasterize the mesh.
        verbose (bool): Whether to print progress.
    """

    if verbose:
        tqdm.write(f'Before postprocess: {vertices.shape[0]} vertices, {faces.shape[0]} faces')

    # Simplify
    if simplify and simplify_ratio > 0:
        mesh = pv.PolyData(vertices, np.concatenate([np.full((faces.shape[0], 1), 3), faces], axis=1))
        mesh = mesh.decimate(simplify_ratio, progress_bar=verbose)
        vertices, faces = mesh.points, mesh.faces.reshape(-1, 4)[:, 1:]
        if verbose:
            tqdm.write(f'After decimate: {vertices.shape[0]} vertices, {faces.shape[0]} faces')

    # Remove invisible faces
    if fill_holes:
        vertices, faces = torch.tensor(vertices).cuda(), torch.tensor(faces.astype(np.int32)).cuda()
        vertices, faces = _fill_holes(
            vertices, faces,
            max_hole_size=fill_holes_max_hole_size,
            max_hole_nbe=fill_holes_max_hole_nbe,
            resolution=fill_holes_resolution,
            num_views=fill_holes_num_views,
            debug=debug,
            verbose=verbose,
        )
        vertices, faces = vertices.cpu().numpy(), faces.cpu().numpy()
        if verbose:
            tqdm.write(f'After remove invisible faces: {vertices.shape[0]} vertices, {faces.shape[0]} faces')

    return vertices, faces


def parametrize_mesh(vertices: np.array, faces: np.array):
    """
    Parametrize a mesh to a texture space, using xatlas.

    Args:
        vertices (np.array): Vertices of the mesh. Shape (V, 3).
        faces (np.array): Faces of the mesh. Shape (F, 3).

    Returns:
        vertices, faces, uvs, vmapping -- xatlas splits vertices along UV seams,
        and ``vmapping`` maps each new vertex to the input vertex it copies, so
        any other per-vertex attribute follows as ``attr[vmapping]``.
    """

    vmapping, indices, uvs = xatlas.parametrize(vertices, faces)

    vertices = vertices[vmapping]
    faces = indices

    return vertices, faces, uvs, vmapping


def barycentric_transfer_attributes(
    src_mesh: trimesh.Trimesh,
    src_attrs: np.ndarray,
    dst_vertices: np.ndarray,
) -> np.ndarray:
    """
    Transfer per-vertex attributes from a source mesh to new vertices via barycentric interpolation on the closest triangle.

    Args:
        src_mesh (trimesh.Trimesh): Source mesh (must have faces).
        src_attrs (np.ndarray): Per-vertex attributes on the source mesh. Shape (V_src, C).
        dst_vertices (np.ndarray): Destination vertex positions. Shape (V_dst, 3).

    Returns:
        np.ndarray: Interpolated attributes for each destination vertex. Shape (V_dst, C).
    """
    src_attrs = np.asarray(src_attrs, dtype=np.float64)
    closest_points, _, triangle_ids = trimesh.proximity.closest_point(
        src_mesh, np.asarray(dst_vertices, dtype=np.float64))
    face_indices = src_mesh.faces[triangle_ids]  # (N, 3)
    bary = _barycentric(src_mesh.vertices, face_indices, closest_points)
    result = sum(bary[:, i:i + 1] * src_attrs[face_indices[:, i]] for i in range(3))
    return result.astype(np.float32)


def nearby_transfer_attributes(
    src_vertices: np.ndarray,
    src_faces: np.ndarray,
    src_attrs: np.ndarray,
    dst_points: np.ndarray,
    k: int = 2,
) -> np.ndarray:
    from scipy.spatial import cKDTree
    src_vertices = np.asarray(src_vertices, dtype=np.float64)
    src_attrs = np.asarray(src_attrs, dtype=np.float64)
    points = np.asarray(dst_points, dtype=np.float64)
    vertex_faces = trimesh.Trimesh(src_vertices, src_faces, process=False).vertex_faces  # -1 padded
    _, near = cKDTree(src_vertices).query(points, k=k)
    cand = vertex_faces[near.reshape(len(points), -1)].reshape(len(points), -1)
    qi, ci = np.nonzero(cand >= 0)
    fi = cand[qi, ci]
    cp = trimesh.triangles.closest_point(src_vertices[src_faces[fi]], points[qi])
    dist = ((cp - points[qi]) ** 2).sum(1)
    # per query, the candidate pair with the smallest distance
    order = np.lexsort((dist, qi))
    best = order[np.unique(qi[order], return_index=True)[1]]
    face_indices = src_faces[fi[best]]
    bary = _barycentric(src_vertices, face_indices, cp[best])
    result = sum(bary[:, i:i + 1] * src_attrs[face_indices[:, i]] for i in range(3))
    return result.astype(np.float32)


def _barycentric(vertices: np.ndarray, face_indices: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, 3) barycentric coordinates of points on triangles ``vertices[face_indices]``,
    clipped to the triangle and renormalised."""
    v0, v1, v2 = (np.asarray(vertices, dtype=np.float64)[face_indices[:, i]] for i in range(3))
    e0, e1 = v1 - v0, v2 - v0
    w = np.asarray(points, dtype=np.float64) - v0
    d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    d20, d21 = (w * e0).sum(1), (w * e1).sum(1)
    denom = d00 * d11 - d01 * d01
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    b1 = (d11 * d20 - d01 * d21) / denom
    b2 = (d00 * d21 - d01 * d20) / denom
    bary = np.stack([1.0 - b1 - b2, b1, b2], axis=1)
    np.clip(bary, 0.0, None, out=bary)
    bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-12)
    return bary


@torch.no_grad()
def bake_vertex_colors_to_texture(
    dense_vertices: np.ndarray,
    dense_faces: np.ndarray,
    dense_vertex_colors: np.ndarray,
    simp_vertices: np.ndarray,
    simp_faces: np.ndarray,
    simp_uvs: np.ndarray,
    texture_size: int = 1024,
) -> np.ndarray:
    """
    Bake per-vertex colors from a dense mesh into a UV-mapped texture on a
    simplified mesh.

    For each texel covered by the simplified mesh in UV space, the 3D position
    is computed via nvdiffrast interpolation, then the closest point on the
    dense mesh is found (``nearby_transfer_attributes``) and its vertex color
    is barycentric-interpolated.
    Uncovered texels are inpainted so that bilinear lookups at chart borders do
    not bleed black.

    Args:
        dense_vertices (np.ndarray): Dense mesh vertices. Shape (Vd, 3).
        dense_faces (np.ndarray): Dense mesh faces. Shape (Fd, 3).
        dense_vertex_colors (np.ndarray): Per-vertex RGB in [0,1]. Shape (Vd, 3).
        simp_vertices (np.ndarray): Simplified (UV-split) mesh vertices. Shape (Vs, 3).
        simp_faces (np.ndarray): Simplified mesh faces. Shape (Fs, 3).
        simp_uvs (np.ndarray): UV coordinates for simplified mesh. Shape (Vs, 2).
        texture_size (int): Output texture resolution (square).

    Returns:
        np.ndarray: Baked texture, shape (texture_size, texture_size, 3), uint8,
        row 0 at v = 1 (the usual image layout for OpenGL-convention UVs).
    """
    device = 'cuda'
    faces_t = torch.tensor(simp_faces.astype(np.int32), dtype=torch.int32, device=device)
    uvs_t = torch.tensor(simp_uvs, dtype=torch.float32, device=device)

    # UVs as clip-space positions for nvdiffrast: [0,1] -> [-1,1], z=0, w=1
    uv_clip = torch.cat([uvs_t * 2 - 1, torch.zeros_like(uvs_t[:, :1]), torch.ones_like(uvs_t[:, :1])], dim=1)
    glctx = dr.RasterizeCudaContext()
    rast_out, _ = dr.rasterize(glctx, uv_clip[None], faces_t, resolution=[texture_size, texture_size])

    # 3D position of each covered texel
    verts_t = torch.tensor(simp_vertices, dtype=torch.float32, device=device)
    pos_map, _ = dr.interpolate(verts_t[None].contiguous(), rast_out, faces_t)
    mask = rast_out[0, :, :, 3] > 0
    positions = pos_map[0][mask].cpu().numpy()

    # Colour of the closest point on the dense mesh
    colors = nearby_transfer_attributes(dense_vertices, dense_faces, dense_vertex_colors, positions)

    texture = np.zeros((texture_size, texture_size, 3), dtype=np.float32)
    mask_np = mask.cpu().numpy()
    texture[mask_np] = colors
    # rasterised rows run from v = 0 upwards; flip to image layout
    texture = np.clip(np.flipud(texture) * 255, 0, 255).astype(np.uint8)
    inpaint_mask = (~np.flipud(mask_np)).astype(np.uint8)
    return cv2.inpaint(texture, inpaint_mask, 3, cv2.INPAINT_TELEA)
