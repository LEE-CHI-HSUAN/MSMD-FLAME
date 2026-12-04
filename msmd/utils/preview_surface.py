"""Orthographic FLAME preview with a depth buffer and smooth vertex lighting."""
import cv2
import numpy as np



def rasterize(points, faces, brightness, size):
    depth = np.full(size * size, -np.inf)
    image = np.full(size * size, 28, np.uint8)
    for batch in np.array_split(faces, (len(faces) + 127) // 128):
        triangles = points[batch]
        low = np.maximum(np.ceil(triangles[:, :, :2].min(axis=1)).astype(int), 0)
        high = np.minimum(np.floor(triangles[:, :, :2].max(axis=1)).astype(int), size-1)
        width, height = (high-low+1).clip(min=0).T
        count = width*height
        face = np.repeat(np.arange(len(batch)), count)
        if not len(face):
            continue
        offset = np.arange(len(face)) - np.repeat(np.cumsum(count)-count, count)
        x = low[face,0] + offset % width[face]
        y = low[face,1] + offset // width[face]
        a,b,c = triangles.transpose(1,0,2)
        ac,bc = a-c,b-c
        area = ac[:,0]*bc[:,1]-ac[:,1]*bc[:,0]
        valid_area = np.abs(area)>1e-8
        area[~valid_area] = 1
        dx,dy = x-c[face,0], y-c[face,1]
        u = (dx*bc[face,1]-dy*bc[face,0])/area[face]
        v = (dy*ac[face,0]-dx*ac[face,1])/area[face]
        w = 1-u-v
        inside = valid_area[face] & (u>=0) & (v>=0) & (w>=0)
        z = u*a[face,2]+v*b[face,2]+w*c[face,2]
        pixel = y*size+x
        np.maximum.at(depth,pixel[inside],z[inside])
        visible = inside & (z==depth[pixel])
        ia,ib,ic = batch[face[visible]].T
        image[pixel[visible]] = (u[visible]*brightness[ia]+v[visible]*brightness[ib]
                                 +w[visible]*brightness[ic])
    return image.reshape(size,size)


def surface_frames(vertices, faces, size=512, *, bounds=None):
    xy = vertices[:, :, :2] * [1, -1]
    low, high = bounds if bounds is not None else (xy.min(axis=(0, 1)), xy.max(axis=(0, 1)))
    projected = (xy - (low+high)/2) * (1.8*size/(high-low).max()) + size
    light = np.array([-0.45, 0.55, 0.75])
    light /= np.linalg.norm(light)
    for frame, screen in zip(vertices, projected):
        a, b, c = frame[faces].transpose(1, 0, 2)
        face_normals = np.cross(b-a, c-a)
        normals = np.zeros_like(frame)
        for corner in faces.T:
            np.add.at(normals, corner, face_normals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        brightness = 68 + 175 * np.maximum(normals @ light, 0)
        gray = rasterize(np.column_stack((screen, frame[:, 2])), faces, brightness, 2*size)
        yield cv2.cvtColor(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
