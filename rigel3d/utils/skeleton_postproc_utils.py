# Source: https://github.com/Seed3D/Puppeteer

import numpy as np
import torch
import matplotlib.pyplot as plt
import trimesh
from collections import defaultdict, deque
from scipy.spatial.distance import cdist

from ..representations.mesh import MeshExtractResult


def pred_joints_and_bones(bone_coor):
    """
    get joints (j,3) and bones (b,2) from (b,2,3), preserve the parent-child relationship
    """
    parent_coords = bone_coor[:, 0, :]  # (b, 3)
    child_coords = bone_coor[:, 1, :]  # (b, 3)

    all_coords = np.vstack([parent_coords, child_coords])  # (2b, 3)
    pred_joints, indices = np.unique(all_coords, axis=0, return_inverse=True)

    b = bone_coor.shape[0]
    parent_indices = indices[:b]
    child_indices = indices[b:]

    pred_bones = np.column_stack([parent_indices, child_indices])

    valid_bones = pred_bones[parent_indices != child_indices]

    return pred_joints, valid_bones


def find_connected_components(joints, bones):
    """Find connected components in the skeleton graph."""
    n_joints = len(joints)
    graph = defaultdict(list)

    # Build adjacency list
    for parent, child in bones:
        graph[parent].append(child)
        graph[child].append(parent)

    visited = [False] * n_joints
    components = []

    for i in range(n_joints):
        if not visited[i]:
            component = []
            queue = deque([i])
            visited[i] = True

            while queue:
                node = queue.popleft()
                component.append(node)

                for neighbor in graph[node]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

            components.append(component)

    return components


def ensure_skeleton_connectivity(
    joints, bones, root_index=None, merge_distance_threshold=0.01
):
    """
    Ensure skeleton is fully connected.
    - If distance < merge_distance_threshold: merge joints
    - If distance >= merge_distance_threshold: connect with bone
    """
    current_joints = joints.copy()
    current_bones = list(bones)
    current_root = root_index

    iteration = 0
    while True:
        components = find_connected_components(current_joints, current_bones)
        if len(components) == 1:
            # print("Successfully ensured skeleton connectivity")
            break

        # Find the globally closest pair of components
        min_distance = float("inf")
        best_pair = None

        for i in range(len(components)):
            for j in range(i + 1, len(components)):
                comp1_joints = current_joints[components[i]]
                comp2_joints = current_joints[components[j]]

                distances = cdist(comp1_joints, comp2_joints)
                min_idx = np.unravel_index(np.argmin(distances), distances.shape)
                distance = distances[min_idx]

                if distance < min_distance:
                    min_distance = distance
                    best_pair = (
                        i,
                        j,
                        components[i][min_idx[0]],
                        components[j][min_idx[1]],
                        min_idx,
                    )

        if best_pair is None:
            print("Warning: Could not find valid component pair to connect")
            break

        comp1_idx, comp2_idx, joint1_idx, joint2_idx, min_idx = best_pair

        if min_distance < merge_distance_threshold:
            # Merge the joints
            # print(f"Iteration {iteration + 1}: Merging closest joints {joint1_idx} and {joint2_idx} "
            #       f"(distance: {min_distance:.4f})")

            # Always merge joint2 into joint1
            merge_map = {joint2_idx: joint1_idx}

            # Update bones
            updated_bones = []
            for parent, child in current_bones:
                new_parent = merge_map.get(parent, parent)
                new_child = merge_map.get(child, child)
                if new_parent != new_child:  # Remove self-loops
                    updated_bones.append([new_parent, new_child])

            # Update root
            if current_root == joint2_idx:
                current_root = joint1_idx

            # Remove the merged joint and update indices
            joint_to_remove = joint2_idx
            mask = np.ones(len(current_joints), dtype=bool)
            mask[joint_to_remove] = False
            current_joints = current_joints[mask]

            # Create index mapping for remaining joints
            old_to_new = {}
            new_idx = 0
            for old_idx in range(len(mask)):
                if mask[old_idx]:
                    old_to_new[old_idx] = new_idx
                    new_idx += 1

            # Update bone indices
            current_bones = [
                [old_to_new[parent], old_to_new[child]]
                for parent, child in updated_bones
                if parent in old_to_new and child in old_to_new
            ]

            # Update root index
            if current_root is not None and current_root in old_to_new:
                current_root = old_to_new[current_root]

        else:
            # Connect with bone
            # print(f"Iteration {iteration + 1}: Connecting closest components with bone {joint1_idx} -> {joint2_idx} "
            #       f"(distance: {min_distance:.4f})")
            current_bones.append([joint1_idx, joint2_idx])

        iteration += 1

        # prevent infinite loops
        if iteration > len(joints):
            print(f"Warning: Maximum iterations reached ({iteration}), stopping")
            break

    current_bones = (
        np.array(current_bones)
        if len(current_bones) > 0
        else np.array([]).reshape(0, 2)
    )

    # Final connectivity verification
    final_components = find_connected_components(current_joints, current_bones)
    if len(final_components) == 1:
        pass
    else:
        print(
            f"Warning: Still have {len(final_components)} disconnected components after {iteration} iterations"
        )

    return current_joints, current_bones, current_root


def merge_duplicate_joints_and_fix_bones(
    joints, bones, tolerance=0.0025, root_index=None
):
    """
    merge duplicate joints that are within a certain tolerance distance, and fix bones to maintain connectivity.
    Also merge bones that become duplicates after joint merging.
    """
    n_joints = len(joints)

    # find merge joint groups
    merge_groups = []
    used = [False] * n_joints

    for i in range(n_joints):
        if used[i]:
            continue

        # find all joints within tolerance distance to joint i
        group = [i]
        for j in range(i + 1, n_joints):
            if not used[j]:
                dist = np.linalg.norm(joints[i] - joints[j])
                if dist < tolerance:
                    group.append(j)
                    used[j] = True

        used[i] = True
        merge_groups.append(group)

        # if len(group) > 1:
        #     print(f"find duplicate joints group: {group}")

    # build merge map: choose representative joint
    merge_map = {}
    for group in merge_groups:
        if root_index is not None and root_index in group:
            representative = root_index
        else:
            representative = group[0]  # else choose the first one as representative
        for joint_idx in group:
            merge_map[joint_idx] = representative

    # track root joint change
    intermediate_root_index = None
    if root_index is not None:
        intermediate_root_index = merge_map.get(root_index, root_index)
        # if intermediate_root_index != root_index:
        #     print(f"root joint index changed from {root_index} to {intermediate_root_index}")

    # update bones: remove self-loop bones, and merge duplicate bones
    updated_bones = []

    for parent, child in bones:
        new_parent = merge_map.get(parent, parent)
        new_child = merge_map.get(child, child)

        if new_parent != new_child:  # remove self-loop bones
            updated_bones.append([new_parent, new_child])

    # remove duplicate bones
    unique_bones = []
    seen_bones = set()

    for bone in updated_bones:
        bone_key = tuple(bone)  # keep the order of [parent, child]
        if bone_key not in seen_bones:
            seen_bones.add(bone_key)
            unique_bones.append(bone)

    # re-index joints to remove unused joints
    used_joint_indices = set()
    for parent, child in unique_bones:
        used_joint_indices.add(parent)
        used_joint_indices.add(child)
    if intermediate_root_index is not None:
        used_joint_indices.add(intermediate_root_index)

    used_joint_indices = sorted(list(used_joint_indices))

    # new index for used joints
    old_to_new = {
        old_idx: new_idx for new_idx, old_idx in enumerate(used_joint_indices)
    }

    final_joints = joints[used_joint_indices]
    final_bones = np.array(
        [[old_to_new[parent], old_to_new[child]] for parent, child in unique_bones]
    )

    final_root_index = None
    if intermediate_root_index is not None:
        final_root_index = old_to_new[intermediate_root_index]
        if root_index is not None and final_root_index != root_index:
            print(f"final root index: {root_index} -> {final_root_index}")

    # removed_joints = n_joints - len(final_joints)
    # removed_bones = len(bones) - len(final_bones)

    # print
    # if removed_joints > 0 or removed_bones > 0:
    #     print(f"merge results:")
    #     print(f"  joint number: {n_joints} -> {len(final_joints)} (remove {removed_joints})")
    #     print(f"  bone number: {len(bones)} -> {len(final_bones)} (remove {removed_bones})")

    # Ensure skeleton connectivity with relaxed threshold
    final_joints, final_bones, final_root_index = ensure_skeleton_connectivity(
        final_joints,
        final_bones,
        final_root_index,
        merge_distance_threshold=tolerance
        * 8,  # More relaxed threshold for connectivity
    )

    if root_index is not None:
        return final_joints, final_bones, final_root_index
    else:
        return final_joints, final_bones


def bones_to_conn(joints, bones, root_index=None):
    """
    Edge list -> parent array, the ``conns`` convention ``bones.pt`` uses.

    ``merge_duplicate_joints_and_fix_bones`` returns an undirected edge list, and
    ``ensure_skeleton_connectivity`` may have added edges pointing "backwards", so
    a parent cannot simply be read off each edge's first column -- a joint would
    end up with two of them. Instead the graph is walked breadth-first from
    ``root_index`` and each joint's parent is whoever reached it first, which
    yields a genuine forest. ``conn[j] == j`` marks a root, matching bones.pt.

    Any component the walk cannot reach (the connectivity pass warns when it gives
    up) is rooted at its own lowest-index joint rather than dropped.
    """
    n_joints = len(joints)
    conn = np.arange(n_joints)
    if n_joints == 0:
        return conn

    graph = defaultdict(list)
    for parent, child in bones:
        graph[parent].append(child)
        graph[child].append(parent)

    # Under hierarchical (BFS) generation order the head of the first surviving
    # bone is the root, so it is the best available guess when the caller does not
    # name one. Under spatial ordering it is instead the lowest joint in z, and
    # the recovered tree is rooted there -- harmless for the direction-agnostic
    # J2J/J2B/B2B metrics, visible in a rendered skeleton's root marker.
    if root_index is None:
        root_index = int(bones[0][0]) if len(bones) > 0 else 0
    root_index = int(root_index)

    visited = [False] * n_joints
    for start in [root_index] + list(range(n_joints)):
        if visited[start]:
            continue
        visited[start] = True
        conn[start] = start  # component root
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor in graph[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    conn[neighbor] = node
                    queue.append(neighbor)

    return conn


def postprocess_bone_coords(bone_coor, tolerance=0.0025):
    """
    A decoded [num_bones, 2, 3] coordinate stream -> (joints, bones, conn).

    Follows MagicArticulate/Puppeteer: dedupe the endpoints into a joint set with
    ``pred_joints_and_bones``, then merge near-coincident joints and reconnect the
    pieces with ``merge_duplicate_joints_and_fix_bones``. ``bones_to_conn`` then
    walks the result into a parent array.

    Returns (None, None, None) if nothing usable came out -- an empty decode, or a
    stream that collapses to a single joint. Shared by the skeleton trainers'
    validation and the inference pipeline, so the two score and ship the same
    skeleton.
    """
    if bone_coor is None or bone_coor.shape[0] == 0:
        return None, None, None

    if torch.is_tensor(bone_coor):
        bone_coor = bone_coor.detach().float().cpu().numpy()
    joints, bones = pred_joints_and_bones(bone_coor)
    if len(joints) < 2 or len(bones) == 0:
        return None, None, None

    joints, bones = merge_duplicate_joints_and_fix_bones(joints, bones, tolerance=tolerance)
    if len(joints) < 2 or len(bones) == 0:
        return None, None, None

    return joints, bones, bones_to_conn(joints, bones)


# source: https://github.com/yfde/Anymate
def skeleton_to_renderable_mesh(joints=None, conns=None, skins=None, device="cpu", joint_colors=None):
    # joint_colors: optional [J, 3] RGB in 0-255, one per joint, replacing the
    # green-root / red-rest scheme (the joint-labelling snapshots colour by label).
    # Joint 0 still gets the larger sphere.
    bone_colors = plt.get_cmap('tab10')
    # Create a scene with both original and processed meshes
    scene = trimesh.Scene()
    # vis_file = mesh_file.replace('object.obj', 'vis.glb')

    safe_conns = conns.clone()
    safe_conns[0]=0

    if joints is not None:
        # create a sphere for each joint
        for j_ix, position in enumerate(joints):
            if j_ix==0:
                sphere = trimesh.primitives.Sphere(radius=0.025)
                sphere.visual.face_colors = [0, 255, 0, 100]  # Red with transparency
            else:
                sphere = trimesh.primitives.Sphere(radius=0.02)
                sphere.visual.face_colors = [255, 0, 0, 100]  # Red with transparency
            if joint_colors is not None:
                sphere.visual.face_colors = [*[int(c) for c in joint_colors[j_ix]], 100]
            sphere.apply_translation(position.cpu().numpy())
            scene.add_geometry(sphere)

        if safe_conns is not None:
            # create a line for each connectivity
            for i, conn in enumerate(safe_conns):
                conn = int(conn)
                if i == conn:
                    continue
                # Create cylinder between joints
                points = [joints[i].cpu().numpy(), joints[conn].cpu().numpy()]
                direction = points[1] - points[0]
                height = np.linalg.norm(direction)
                cylinder = trimesh.primitives.Cylinder(radius=0.01, height=height)

                # Calculate rotation matrix to align cylinder with direction
                direction = direction / height  # Normalize direction vector
                up_vector = np.array([0, 0, 1])
                rotation_matrix = trimesh.geometry.align_vectors(up_vector, direction)

                # Apply rotation and translation to cylinder
                cylinder.apply_transform(rotation_matrix)
                cylinder.apply_translation(points[0] + direction * height/2)

                cylinder.visual.face_colors = [0, 0, 255, 100]  # Blue
                scene.add_geometry(cylinder)

    # Merge all geometries in the scene into one mesh
    merged_mesh = scene.dump(concatenate=True)

    vertices = torch.from_numpy(merged_mesh.vertices.copy()).float().to(device)
    faces = torch.from_numpy(merged_mesh.faces.copy()).long().to(device)

    # Optionally extract vertex colors or attributes if needed
    vertex_attrs = None
    if merged_mesh.visual.vertex_colors is not None:
        vertex_attrs = torch.from_numpy(merged_mesh.visual.vertex_colors[:, :3]).float().to(device) / 255.0  # normalize RGB

    mesh_result = MeshExtractResult(
        vertices=vertices,
        faces=faces,
        vertex_attrs=vertex_attrs,
    )
    return mesh_result
