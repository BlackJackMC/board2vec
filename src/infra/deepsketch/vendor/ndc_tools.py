# Source: https://github.com/Nauhcnay/Deep-Sketch-Vectorization/tree/690a54840c20441b2900e3987388f334cd2cf2af
# Copyright (c) 2022 Nauhcnay. MIT License; see LICENSE.
import torch
import numpy as np
import cv2
from torch.nn import functional as F
from scipy.signal import convolve2d
from scipy.ndimage import correlate
from skimage.morphology import skeletonize


def get_pt_mask(edge_map_x, edge_map_y):
    edge_map_x = edge_map_x.astype(bool)
    edge_map_y = edge_map_y.astype(bool)
    grid_mask_x = roll_edge(edge_map_x, -1, 'x').astype(int) + edge_map_x.astype(int)
    grid_mask_y = roll_edge(edge_map_y, -1, 'y').astype(int) + edge_map_y.astype(int)
    grid_mask_all = (grid_mask_x.astype(bool) | grid_mask_y.astype(bool)).astype(float)
    return grid_mask_x.astype(int), grid_mask_y.astype(int), grid_mask_all

def get_valence_np(edge_map_x, edge_map_y):
    edge_map_x = edge_map_x.astype(bool)
    edge_map_y = edge_map_y.astype(bool)
    valence_x, valence_y, pt_mask = get_pt_mask(edge_map_x, edge_map_y)

    
    valence_map = valence_x + valence_y
    assert valence_map.max() <= 4

    
    return valence_map, pt_mask

def init_base_coord(pt_map, device, gsizes):










    b, _, h, w = pt_map.shape
    base_coord = []
    for gsize in gsizes:
        gsize = float(gsize)
        hg = int(h * gsize)
        wg = int(w * gsize)
        assert hg == h * gsize
        assert wg == w * gsize
        xs = torch.linspace(start = gsize / 2, end = wg - gsize / 2, steps = w) 
        ys = torch.linspace(start = gsize / 2, end = hg - gsize / 2, steps = h)
        xx, yy = torch.meshgrid(xs, ys, indexing = 'xy')
        base_coord.append(torch.stack((xx, yy), dim = -1).unsqueeze(0).permute(0, 3, 1, 2))
    base_coord = torch.cat(base_coord, dim = 0)
    return base_coord.to(device)

def pre_to_map(edge_pre, stroke_mask = None):
















    softmax = torch.nn.Softmax(dim = -1)
    relu = torch.nn.ReLU()

    
    c = edge_pre.shape[-1]
    if c == 4:
        edge_map_temp = softmax(edge_pre)
        edge_mask = edge_map_temp.argmax(dim = -1)
        edge_mask = F.one_hot(edge_mask, num_classes=4)
        
        
        
        edge_map_temp = (edge_map_temp + 2) * edge_mask +  edge_map_temp * (1 - edge_mask)
        edge_map_temp = edge_map_temp - 1
        
        
        edge_map = torch.clamp(relu(edge_map_temp), min = 0, max = 1)
        edge_map_x = edge_map[...,1] + edge_map[...,3]
        edge_map_y = edge_map[...,2] + edge_map[...,3]

    
    elif c == 2:
        edge_mask = (torch.sigmoid(edge_pre) > 0.5).float()
        edge_prediction = torch.sigmoid(edge_pre)
        edge_prediction = (edge_prediction + 1) * edge_mask + (edge_prediction - 1) * (1 - edge_mask)
        edge_map = torch.clamp(relu(edge_prediction), min = 0, max = 1)
        edge_map_x = edge_map[...,0]
        edge_map_y = edge_map[...,1]
    
    else:
        
        assert c == 1
        edge_map = edge_pre.squeeze(dim = -1).long()
        edge_map_x = torch.logical_or((edge_map == 1), (edge_map == 3)).float()
        edge_map_y = torch.logical_or((edge_map == 2), (edge_map == 3)).float()
        edge_map = F.one_hot(edge_map, num_classes = 4).float()
    
    if stroke_mask is not None:
        edge_map_x = edge_map_x * stroke_mask.squeeze().long()
        edge_map_y = edge_map_y * stroke_mask.squeeze().long()
    return edge_map_x, edge_map_y, edge_map

def roll_edge(edge, shift, axis):
    assert len(edge.shape) == 2
    assert shift != 0
    edge_ = edge.copy().astype(bool)
    if axis == 'x':
        if shift > 0:
            edge_[-shift:, :] = False
        else:
            edge_[:-shift, :] = False
        return np.roll(edge_, shift = shift, axis = 0)
    elif axis == 'y':
        if shift > 0:
            edge_[:, -shift:] = False
        else:
            edge_[:, :-shift] = False
        return np.roll(edge_, shift = shift, axis = 1)
    else:
        raise ValueError("axis could only be x or y but got %s"%axis)

def logical_minus(a, b):
    assert a.shape == b.shape
    assert a.dtype == bool
    assert b.dtype == bool
    return a^b&a

def map_to_lines(edge_map, keypt_map, tensor_input = False, refine = False):













    












    if tensor_input:
        edge_map = edge_map.squeeze().detach().to(bool).cpu().numpy()
        keypt_map = keypt_map.squeeze().detach().cpu().numpy()
    h, w, _= edge_map.shape
    
    if refine:
        edge_map = edge_map.astype(bool)
        
        edge_map = cut_branch(edge_map)
        skel = remove_stray(edge_map[..., 0]|edge_map[..., 1])



        
        skel = edge_map[..., 0] | edge_map[..., 1]
        skel = remove_parallel(skel, edge_map)
        edge_map = fill_edge_hole(edge_map & skel[..., np.newaxis])
        edge_map = cut_branch(edge_map & skel[..., np.newaxis])
        

    assert edge_map.shape[0] == keypt_map.shape[0] and edge_map.shape[1] == keypt_map.shape[1]
    
























    
    
    
    wherex_left = np.where( edge_map[1:,:,0] )
    wherex_right = ( wherex_left[0] + 1, wherex_left[1] )
    wherey_up = np.where( edge_map[:,1:,1] )
    wherey_down = ( wherey_up[0], wherey_up[1] + 1 )
    
    
    line_segments = np.zeros( ( len(wherex_left[0]) + len(wherey_up[0]), 2, 2 ), dtype = keypt_map.dtype )
    
    line_segments[ :len(wherex_left[0]), 0, : ] = keypt_map[ wherex_left ]
    line_segments[ :len(wherex_left[0]), 1, : ] = keypt_map[ wherex_right ]
    line_segments[ len(wherex_left[0]):, 0, : ] = keypt_map[ wherey_up ]
    line_segments[ len(wherex_left[0]):, 1, : ] = keypt_map[ wherey_down ]
    
    line_segments = line_segments[ ( line_segments[:,0,:] != line_segments[:,1,:] ).any( axis = 1 ) ]
    lines = line_segments.reshape( -1, 2 )
    
    
    
    
    lines_map_x2 = np.zeros((h, w)).astype(object)
    lines_map_y2 = np.zeros((h, w)).astype(object)
    xmask = ( keypt_map[ wherex_left ] != keypt_map[ wherex_right ] ).any( axis = 1 )
    lines_map_x2[ wherex_right[0][xmask], wherex_right[1][xmask] ] = list(zip( keypt_map[ wherex_left ][xmask], keypt_map[ wherex_right ][xmask] ))
    ymask = ( keypt_map[ wherey_up ] != keypt_map[ wherey_down ] ).any( axis = 1 )
    lines_map_y2[ wherey_down[0][ymask], wherey_down[1][ymask] ] = list(zip( keypt_map[ wherey_up ][ymask], keypt_map[ wherey_down ][ymask] ))
    
    
    
    
    
    
    
    
    
    lines_map_x = lines_map_x2
    lines_map_y = lines_map_y2
    
    return lines, lines_map_x, lines_map_y, edge_map

def remove_stray(skel, thr = 6):
    _, edge_regions = cv2.connectedComponents(skel.astype(np.uint8), connectivity = 8)
    mask = np.zeros(skel.shape).astype(bool)
    for r in np.unique(edge_regions):
        if r == 0: continue
        m = edge_regions == r
        if m.sum() < thr: mask[m] = True
    skel = skel & ~mask
    return skel

def remove_parallel(skel, edge_map, stray_thr = 6):
    skel = skeletonize(skel)
    
    skel = remove_stray(skel, stray_thr)
    
    skel_4way = logical_minus(roll_edge(skel, -1, 'x'), skel) & roll_edge(skel, 1, 'y')
    skel = skel | skel_4way
    skel = np.repeat(skel[..., np.newaxis], 2, axis = -1)
    
    skel_ = edge_map & skel
    skel_ = skel_[..., 0] | skel_[..., 1]
    skel_4way = logical_minus(roll_edge(skel_, -1, 'x'), skel_)
    skel_4way = roll_edge(roll_edge(skel_4way, -1, 'y'), 1, 'x') & roll_edge(skel_, 1, 'x')
    skel = skel_ | skel_4way
    return skel

def cut_branch(edge_map):
    edge_x = edge_map[..., 0]
    edge_y = edge_map[..., 1]
    cross_k = np.array([[0,1,0],[1,1,1],[0,1,0]]).astype(np.uint8)
    val_map, _ = get_valence_np(edge_x, edge_y)
    end_map = val_map == 1
    junc_map = val_map > 2
    branch_map = convolve2d(end_map.astype(float), cross_k, mode = 'same', boundary = 'fill', fillvalue = 0) > 0
    branch_map = branch_map & junc_map
    branch_map = cv2.dilate(branch_map.astype(np.uint8), cross_k, iterations = 1 ) > 0
    branch_map = branch_map & end_map
    edge_x_ = logical_minus(edge_x, branch_map)
    edge_y_ = logical_minus(edge_y, branch_map)
    branch_map_ = logical_minus(branch_map, edge_x | edge_y)
    edge_x = logical_minus(edge_x_, roll_edge(branch_map_, 1, 'x'))
    edge_y = logical_minus(edge_y_, roll_edge(branch_map_, 1, 'y'))
    return np.stack((edge_x, edge_y), axis = -1)

def fill_edge_hole(edge_map):
    edge_x = edge_map[..., 0]
    edge_y = edge_map[..., 1]
    
    kernel_x_hole = np.array([[-1, 1, -1], [-1, -1, -1], [-1, 1, -1]])
    kernel_y_hole = np.array([[-1, -1, -1], [1, -1, 1], [-1, -1, -1]])
    hole_x = convolve2d(edge_x, kernel_x_hole, mode = 'same', boundary = 'fill', fillvalue = 0) == 2
    hole_y = convolve2d(edge_y, kernel_y_hole, mode = 'same', boundary = 'fill', fillvalue = 0) == 2
    edge_x = edge_x | hole_x
    edge_y = edge_y | hole_y




















    kernel_xy1_hole = np.array([[1, -1, 0], [1, -1, 0], [-1, 1, 0]])
    kernel_xy2_hole = np.array([[-1, 1, 0], [-1, 1, 0], [1, -1, 0]])
    kernel_yx1_hole = np.array([[1, 1, -1], [-1, -1, 1], [0, 0, 0]])
    kernel_yx2_hole = np.array([[-1, -1, 1], [1, 1, -1], [0, 0, 0]])
    kernel_yx1_overlap = np.array([[1, 1, -1], [-1, 1, 1], [0, 0, 0]])
    kernel_yx2_overlap = np.array([[-1, -1, 1], [1, 1, 1], [0, 0, 0]])
    kernel_xy1_overlap = np.array([[1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    kernel_xy2_overlap = np.array([[-1, 1, 0], [-1, 1, 0], [1, 1, 0]])
    hole_y1 = correlate(edge_x.astype(int), kernel_xy1_hole, mode = 'constant') == 3
    hole_y2 = correlate(edge_x.astype(int), kernel_xy2_hole, mode = 'constant') == 3
    hole_y3 = correlate(edge_x.astype(int), kernel_xy1_overlap, mode = 'constant') == 4
    hole_y4 = correlate(edge_x.astype(int), kernel_xy2_overlap, mode = 'constant') == 4
    hole_x1 = correlate(edge_y.astype(int), kernel_yx1_hole, mode = 'constant') == 3
    hole_x2 = correlate(edge_y.astype(int), kernel_yx2_hole, mode = 'constant') == 3
    hole_x3 = correlate(edge_y.astype(int), kernel_yx1_overlap, mode = 'constant') == 4
    hole_x4 = correlate(edge_y.astype(int), kernel_yx2_overlap, mode = 'constant') == 4
    edge_x = logical_minus( edge_x | hole_x1 | hole_x2 | hole_x3 | hole_x4, roll_edge(hole_y4, 1, 'x') | hole_y3)
    edge_y = logical_minus( edge_y | hole_y1 | hole_y2 | hole_y3 | hole_y4, roll_edge(hole_x4, 1, 'y') | hole_x3)
    
    val_map, _ = get_valence_np(edge_map[..., 0], edge_map[..., 1])
    kernel_tt_x = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 0]])
    kernel_tt_y = np.array([[0, 0, 0], [1, 1, 0], [0, 0, 0]])
    branch_x = correlate((val_map >= 3).astype(int), kernel_tt_x, mode = 'constant') == 2
    branch_y = correlate((val_map >= 3).astype(int), kernel_tt_y, mode = 'constant') == 2
    edge_x = logical_minus(edge_x, branch_x)
    edge_y = logical_minus(edge_y, branch_y)
    return np.stack((edge_x, edge_y), axis = -1)