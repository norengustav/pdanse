#####################################################
# Creator: Anubhab Ghosh 
# Jul 2024
#####################################################
import torch
import numpy as np
import sys
from itertools import product
from os import path
# __file__ should be defined in this case
PARENT_DIR = path.dirname(path.dirname(path.abspath(__file__)))
sys.path.append(PARENT_DIR)

DEVICE = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")
# DEVICE = "cpu"

H_MAT = np.array([[-0.29655   , -0.65610015, -0.14062913],
       [ 0.167385  ,  1.28521403,  0.48309424],
       [ 0.80722945,  1.11373544,  0.19406828],
       [ 0.37687969,  0.70889964,  1.35168508],
       [ 0.20823849,  1.1607876 , -0.14129446],
       [-0.02011361, -0.28262642, -0.73061943]])

H_MAT_20_3 = np.array([[-0.5019078 ,  0.08877183, -1.14255584],
       [ 0.31169066,  0.06962256,  1.01004571],
       [-0.97777076,  0.35543214, -0.93074866],
       [-1.27565239, -0.42759621,  1.39425411],
       [-0.15370637,  1.13187786, -0.75911815],
       [ 1.53581576, -0.30581477, -1.55684635],
       [ 0.18864538,  0.15687364, -0.01239661],
       [ 0.3184348 ,  0.94844539, -0.58041691],
       [-0.45339505,  0.86429909,  1.97623839],
       [ 0.48483795, -1.38253056,  0.85507666],
       [-0.69904542, -0.81657833, -0.97899936],
       [-0.60098901,  1.51324118,  0.98801929],
       [-0.50598861, -1.04347241, -0.00914073],
       [-1.37384524,  0.47226885, -0.56059142],
       [ 0.56374727,  0.09839222, -1.58665829],
       [-0.0642487 , -1.17820093,  1.19915327],
       [ 0.47156159,  0.83786034,  1.44247746],
       [ 0.59715946,  0.43017657, -0.49867442],
       [-1.47707839,  0.17863892, -1.16145985],
       [-1.58248587, -1.30369811,  0.56631576]])

H_MAT_40_10 = np.array([[-0.88120233,  0.38033083, -1.34173166,  1.38610304, -0.36470642,
        -0.53781795, -1.13743988,  0.73865441,  1.8031394 , -2.30767578],
       [-0.54039292,  0.99221175,  0.82491448, -1.03304126,  1.33027759,
        -0.67890945,  0.94437028,  0.6320235 , -1.24206051,  0.41224409],
       [ 0.54859998, -0.03952129,  1.79813045,  1.0616847 ,  0.38334989,
         0.36303665,  0.3560508 , -0.94495983, -0.50805722,  0.62582431],
       [-0.00716092,  0.9660218 , -0.31328566,  0.96798822,  0.12401318,
        -0.20126526,  0.96277787,  1.58394883, -0.55421699, -0.26186858],
       [ 1.23785833, -0.16566669,  0.67692592, -0.60572031, -0.26121956,
         0.46383469, -0.5009442 , -1.74359739,  0.36984685,  0.51077143],
       [-0.03179229,  2.14083166,  0.41435093, -1.72693341, -0.35354071,
        -0.15623602,  0.2127925 ,  0.074585  ,  0.56090133, -0.54296294],
       [-0.12566325,  1.1004751 ,  0.64915417,  0.49941894,  0.30162641,
         0.7458649 ,  0.37847788,  0.81929265, -0.84404681,  0.43432949],
       [ 0.11722507, -0.63851003,  0.24648319, -1.08021875, -0.1620277 ,
         0.25477227,  1.07520841, -0.07597726, -0.36299756, -2.10199268],
       [-0.67605313,  1.77317204, -0.56360013,  1.12772039,  0.35841513,
         2.08020837,  0.02496948, -0.32713277,  0.1341115 , -1.1081083 ],
       [-0.67336924, -0.66349826,  1.12308032, -0.17654585,  0.83544485,
         0.0929489 , -1.48116277,  0.12386776, -0.54632086, -0.27714109],
       [ 1.04442889, -0.18825297, -1.23460959, -1.03932408,  0.82730725,
         0.28392052, -0.16481125,  0.15264893, -1.15812565,  0.2097871 ],
       [-1.03292665, -0.53139289, -1.70195028,  0.55955786,  0.02091374,
         0.47574808,  0.82086929, -0.63218972,  0.88944959, -0.03016083],
       [-1.27202282,  0.62605459, -0.34105808,  0.57966899, -1.54941442,
         1.5367264 ,  0.83313884,  1.85481686, -0.30909721,  0.91148082],
       [-0.75072109,  2.15058072,  1.46575865,  1.30824671, -0.16114261,
        -2.25027254,  1.07384954,  0.91929585, -0.74715193,  0.04211679],
       [-0.90345668,  0.95085177, -1.11526914, -1.13125715, -0.56763562,
        -0.75815582,  1.27857192,  1.05075732,  1.5264975 , -0.30490788],
       [ 0.79981376,  0.4475585 , -0.25436871, -0.537294  , -2.07333053,
         1.11854156, -0.97763232, -0.58008499, -0.64777873, -0.9249666 ],
       [-0.99476587,  2.2226605 ,  0.83199586,  0.62363707,  2.13526892,
         0.53470343,  0.61737589,  0.83929575,  0.44246004, -0.16626261],
       [ 0.19534494, -0.56805067, -0.38890506,  0.05067165, -0.83825679,
        -0.13531065, -0.64749133, -0.03898649, -0.81736773, -0.78310342],
       [-0.39044979, -0.94075062,  0.10474803,  0.12492377, -0.75208213,
        -0.12688106, -0.16952475, -0.29397127,  1.30359782,  1.12579606],
       [ 0.87992998, -0.45749947,  0.68790417,  0.63009958, -1.42542403,
        -2.20284   , -0.75270257, -0.6690503 , -0.95059087,  1.16556241],
       [-1.26812704, -1.95487253,  0.58591822, -1.14133015,  1.50202883,
         1.40791984,  0.04243461, -0.0535967 ,  0.32010158,  0.20610118],
       [ 0.17314598, -1.70495974, -1.13631388,  1.21108806, -0.58804901,
         0.88063281,  0.6721031 , -0.91959471,  0.01661605, -0.25639122],
       [ 0.77744194, -0.07305265,  0.26716553,  0.12885982,  0.24581698,
        -0.11152057, -0.42300598,  0.50352873,  0.23027077,  0.89857784],
       [ 1.62756479, -0.20151554,  0.35288549, -1.97658742, -0.21947883,
         0.56462432, -0.19465725, -0.10548191,  0.17302297,  0.17481475],
       [ 1.03628381,  1.74705846,  1.40775444, -0.8687871 ,  1.89921112,
         1.08424693,  0.2831093 ,  0.56861843,  1.09919039,  0.2472648 ],
       [-0.28103005, -2.1232131 , -0.32709389,  0.43673277,  1.25919719,
        -1.56181415, -0.12820362,  0.15555212, -1.20746596, -1.53080462],
       [ 0.68138371,  0.06076009, -1.37231909, -0.18987691, -1.29045158,
        -0.32653595, -1.39778818,  0.14867249, -0.15868293, -0.48728142],
       [ 2.38442923, -0.07248209,  0.00353147,  0.80084082, -0.89826072,
         0.9283501 ,  1.86060965, -0.29784365,  0.31722512,  0.12393209],
       [-1.43459384, -0.2926954 ,  0.14904264, -0.52797945,  0.27427264,
         0.23195501,  0.29086959,  1.08899741,  1.2728578 , -0.64275575],
       [ 0.25305175, -0.01249469,  0.38832202, -0.820526  , -0.04334283,
        -0.14705992, -1.5920366 , -1.67070866,  0.3382379 , -1.29028167],
       [-0.99383866,  0.16202945, -0.87863668, -0.15511619, -0.30748553,
        -2.51842885,  2.79078824,  0.57118974,  1.22337293, -1.0030981 ],
       [-1.73649222, -1.44809976,  0.29198613, -1.60330375, -0.73407577,
         1.05066156, -0.40795625,  2.3331484 ,  0.90626463, -0.10494177],
       [ 0.07229511, -0.28635583, -1.01677973,  0.39997559,  1.38595847,
         2.92245346,  1.0460631 ,  0.11540176,  1.44168081,  0.5681475 ],
       [ 0.72649739, -0.88811695, -0.10666877, -1.60039616,  1.77361933,
         0.60983551, -0.05792821, -0.64178798, -0.30039957,  0.1541328 ],
       [ 0.60185491,  0.41907185,  0.88617083, -1.58542931, -0.16787961,
         0.60725249, -0.22525884, -0.55103511,  0.91258412,  0.964906  ],
       [-0.41771283, -1.2664577 ,  0.03187002, -0.46798785, -0.7779083 ,
         0.51588365, -0.04093894, -0.36560754,  0.09053372, -0.02574667],
       [ 1.32477945,  1.09185182,  1.01066661,  0.19859099, -1.51934307,
        -0.87906651, -1.25599832, -0.34826297,  1.57178749,  0.09949407],
       [ 0.22175427, -0.78331953, -1.1191048 ,  1.89941223,  1.47794201,
         1.22869073,  0.91850938,  0.0921439 , -0.47237046,  1.26504548],
       [ 0.62996413,  1.09404697, -2.2963546 ,  0.88520698, -0.8306579 ,
        -0.6058931 , -1.92488569, -0.77772268, -1.21486099,  0.07412539],
       [-0.42933117,  0.96174695,  0.02822732,  1.06794797, -1.05606519,
         0.60366697, -1.47106855,  1.64367241,  0.92758157,  0.51212086]])

H_MAT_NORM_30_col = np.divide(H_MAT_40_10[:30,:], np.linalg.norm(H_MAT_40_10[:30,:], axis=1).reshape((-1,1)))

H_MAT_NORM_row = np.divide(H_MAT, np.linalg.norm(H_MAT, axis=0))
H_MAT_NORM_col = np.divide(H_MAT, np.linalg.norm(H_MAT, axis=1).reshape((-1,1)))
H_MAT_NORM_20_col = np.divide(H_MAT_20_3, np.linalg.norm(H_MAT_20_3, axis=1).reshape((-1,1)))
H_MAT_NORM_15_col = np.divide(H_MAT_20_3[:15,:], np.linalg.norm(H_MAT_20_3[:15,:], axis=1).reshape((-1,1)))
H_MAT_NORM_3_col = np.divide(H_MAT_20_3[:3,:], np.linalg.norm(H_MAT_20_3[:3,:], axis=1).reshape((-1,1)))

IMG_SIZE = 8

def identity_hfn(x):
    return x

def splice32_hfn(x):
    return x[...,0:2] 

def splice31_hfn(x):
    return x[...,0:1]

def square_hfn(x):
    if type(x).__module__ == np.__name__:
        return np.square(x) #np.square(x+5) 
    elif type(x).__module__ == torch.__name__:
        return torch.square(x) #torch.square(x+5)
    
#def scaled_square_hfn(x, d=1.0/20):
#    if type(x).__module__ == np.__name__:
#        return d * np.square(x) #np.square(x+5) 
#    elif type(x).__module__ == torch.__name__:
#        return d * torch.square(x) #torch.square(x+5)
    
def scaled_square_hfn(x, d=1.0):
    if type(x).__module__ == np.__name__:
        return np.square(d*H_MAT_NORM_col @ x) #np.square(x+5) 
    elif type(x).__module__ == torch.__name__:
        #print((d*(torch.from_numpy(H_MAT).type(torch.FloatTensor).requires_grad_(False))).shape, x.shape)
        if len(x.shape) == 1:
            return torch.square(torch.einsum('ij,j->i', d*torch.from_numpy(H_MAT_NORM_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 2:
            return torch.square(torch.einsum('ij,tj->ti', d*torch.from_numpy(H_MAT_NORM_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 3:
            return torch.square(torch.einsum('ij,ntj->nti', d*torch.from_numpy(H_MAT_NORM_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 4:
            return torch.square(torch.einsum('ij,lntj->lnti', d*torch.from_numpy(H_MAT_NORM_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)

def scaled_square_col_hfn(x, d=1.0):
    if type(x).__module__ == np.__name__:
        return np.square(d*H_MAT_NORM_20_col @ x) #np.square(x+5) 
    elif type(x).__module__ == torch.__name__:
        #print((d*(torch.from_numpy(H_MAT).type(torch.FloatTensor).requires_grad_(False))).shape, x.shape)
        if len(x.shape) == 1:
            return torch.square(torch.einsum('ij,j->i', d*torch.from_numpy(H_MAT_NORM_20_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 2:
            return torch.square(torch.einsum('ij,tj->ti', d*torch.from_numpy(H_MAT_NORM_20_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 3:
            return torch.square(torch.einsum('ij,ntj->nti', d*torch.from_numpy(H_MAT_NORM_20_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 4:
            return torch.square(torch.einsum('ij,lntj->lnti', d*torch.from_numpy(H_MAT_NORM_20_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        
def scaled_square_col_15_hfn(x, d=1.0):
    if type(x).__module__ == np.__name__:
        return np.square(d*H_MAT_NORM_15_col @ x) #np.square(x+5) 
    elif type(x).__module__ == torch.__name__:
        #print((d*(torch.from_numpy(H_MAT).type(torch.FloatTensor).requires_grad_(False))).shape, x.shape)
        if len(x.shape) == 1:
            return torch.square(torch.einsum('ij,j->i', d*torch.from_numpy(H_MAT_NORM_15_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 2:
            return torch.square(torch.einsum('ij,tj->ti', d*torch.from_numpy(H_MAT_NORM_15_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 3:
            return torch.square(torch.einsum('ij,ntj->nti', d*torch.from_numpy(H_MAT_NORM_15_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 4:
            return torch.square(torch.einsum('ij,lntj->lnti', d*torch.from_numpy(H_MAT_NORM_15_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)

def scaled_square_col_3_hfn(x, d=1.0):
    if type(x).__module__ == np.__name__:
        return np.square(d*H_MAT_NORM_3_col @ x) #np.square(x+5)
    elif type(x).__module__ == torch.__name__:
        #print((d*(torch.from_numpy(H_MAT).type(torch.FloatTensor).requires_grad_(False))).shape, x.shape)
        if len(x.shape) == 1:
            return torch.square(torch.einsum('ij,j->i', d*torch.from_numpy(H_MAT_NORM_3_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 2:
            return torch.square(torch.einsum('ij,tj->ti', d*torch.from_numpy(H_MAT_NORM_3_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 3:
            return torch.square(torch.einsum('ij,ntj->nti', d*torch.from_numpy(H_MAT_NORM_3_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 4:
            return torch.square(torch.einsum('ij,lntj->lnti', d*torch.from_numpy(H_MAT_NORM_3_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)

def scaled_square_col_30_hfn(x, d=1.0):
    if type(x).__module__ == np.__name__:
        return np.square(d*H_MAT_NORM_30_col @ x) #np.square(x+5) 
    elif type(x).__module__ == torch.__name__:
        #print((d*(torch.from_numpy(H_MAT).type(torch.FloatTensor).requires_grad_(False))).shape, x.shape)
        if len(x.shape) == 1:
            return torch.square(torch.einsum('ij,j->i', d*torch.from_numpy(H_MAT_NORM_30_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 2:
            return torch.square(torch.einsum('ij,tj->ti', d*torch.from_numpy(H_MAT_NORM_30_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 3:
            return torch.square(torch.einsum('ij,ntj->nti', d*torch.from_numpy(H_MAT_NORM_30_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)
        elif len(x.shape) == 4:
            return torch.square(torch.einsum('ij,lntj->lnti', d*torch.from_numpy(H_MAT_NORM_30_col).type(torch.FloatTensor).to(DEVICE).requires_grad_(False), x)) #torch.square(x+5)

def scaled_cubic_hfn(x, d=1.0/20):
    return d * x**3 

def sigmoid_hfn(x):
    if type(x).__module__ == np.__name__:
        return 1.0 / (1.0 + np.exp(-x))
    elif type(x).__module__ == torch.__name__:
        return 1.0 / (1.0 + torch.exp(-x))

def relu_hfn(x):
    if type(x).__module__ == np.__name__:
        return np.maximum(0,x)
    elif type(x).__module__ == torch.__name__:
        return torch.relu(x)

def cubic_hfn(x):
    return (x)**3

def lincubic_hfn(x):
    return x + (x)**3

def abs_hfn(x):
    if type(x).__module__ == np.__name__:
        return np.abs(x)
    elif type(x).__module__ == torch.__name__:
        return torch.abs(x)

def cart2sph3dmod_hfn(x):
    if type(x).__module__ == np.__name__:
        hx = np.zeros_like(x)
        hx[0] = np.sqrt(np.sum(np.square(x)))
        hx[1] = np.arctan2(x[1], x[0]+1e-10) #np.sign(x[1]) * np.arccos(x[0] / np.sqrt(np.sum(np.square(x)[:2]))) 
        #hx[2] = np.arccos(x[2] / (np.sqrt(np.sum(np.square(x))))) #x[2] #np.arccos(x[2] / (np.sqrt(np.sum(np.square(x)))))
        hx[2] = np.arctan2(x[2], (np.sqrt(x[0]**2 + x[1]**2))) #x[2] #np.arccos(x[2] / (np.sqrt(np.sum(np.square(x)))))
        assert not np.isnan(hx).any(), "NaNs in measurement function, x={}, hx={}".format(x, hx)

    elif type(x).__module__ == torch.__name__:
        hx = torch.zeros_like(x)
        hx[...,0] = torch.sqrt(torch.sum(torch.square(x), -1))
        hx[...,1] = torch.atan2(x[...,1], x[...,0]+1e-10) # torch.sign(x[...,1]) * torch.acos(torch.div(x[...,0], torch.sqrt(torch.sum(torch.square(x)[...,:2]))))
        #hx[...,2] = torch.acos(torch.div(x[...,2], torch.sqrt(torch.sum(torch.square(x), -1)))) #torch.acos(torch.div(x[...,2], torch.sqrt(torch.sum(torch.square(x), -1)))) x[...,2]
        hx[...,2] = torch.atan2(x[...,2], torch.sqrt(torch.square(x[...,0]) + torch.square(x[...,1]))) #torch.acos(torch.div(x[...,2], torch.sqrt(torch.sum(torch.square(x), -1)))) x[...,2]
        assert not torch.isnan(hx).any(), "NaNs in measurement function, x={}, hx={}".format(x, hx)

    return hx

def cart2polar2d_hfn(x):
    if type(x).__module__ == np.__name__:
        hx = np.zeros_like(x)
        hx[0] = np.sqrt(np.sum(np.square(x)))
        hx[1] = np.arctan2(x[1], x[0]+1e-10) #np.sign(x[1]) * np.arccos(x[0] / np.sqrt(np.sum(np.square(x)[:2]))) 
        assert not np.isnan(hx).any(), "NaNs in measurement function, x={}, hx={}".format(x, hx)

    elif type(x).__module__ == torch.__name__:
        hx = torch.zeros_like(x)
        hx[...,0] = torch.sqrt(torch.sum(torch.square(x), -1))
        hx[...,1] = torch.atan2(x[...,1], x[...,0]+1e-10) # torch.sign(x[...,1]) * torch.acos(torch.div(x[...,0], torch.sqrt(torch.sum(torch.square(x)[...,:2]))))
        #hx[...,2] = torch.acos(torch.div(x[...,2], torch.sqrt(torch.sum(torch.square(x), -1)))) #torch.acos(torch.div(x[...,2], torch.sqrt(torch.sum(torch.square(x), -1)))) x[...,2]
        assert not torch.isnan(hx).any(), "NaNs in measurement function, x={}, hx={}".format(x, hx)

    return hx

C_points_torch = torch.stack([torch.Tensor([i,j]) for i, j in product(torch.linspace(-30, 30, IMG_SIZE), torch.linspace(-40, 40, IMG_SIZE))]).to(DEVICE)

def highdim_psf_hfn(x):
    if type(x).__module__ == np.__name__:
        C_points = np.vstack([np.array([i,j]) for i, j in product(np.linspace(-30, 30, IMG_SIZE), np.linspace(-40, 40, IMG_SIZE))])
        d_arr = np.linalg.norm(C_points - x[:2], axis=1)**2
        h_x_arr = 10.0 * np.exp(-0.5 * np.divide(d_arr, 1e-12 + np.abs(np.array(x[2]))))
    elif type(x).__module__ == torch.__name__:
        #C_points = torch.stack([torch.Tensor([i,j]) for i, j in product(torch.linspace(-30, 30, IMG_SIZE), torch.linspace(-40, 40, IMG_SIZE))]).to(DEVICE)
        print(x.shape)
        if len(x.shape) == 3:
            C_points_rep = torch.repeat_interleave(torch.repeat_interleave(C_points_torch.unsqueeze(0), x.shape[1], dim=0).unsqueeze(0), x.shape[0], dim=0)
            x_rep = torch.repeat_interleave(x.unsqueeze(-2), IMG_SIZE**2, dim=-2)
            d_arr = torch.norm(torch.div(C_points_rep - x_rep[...,:2], 1e-12 + ((torch.abs(x_rep[...,2]))**(0.5)).unsqueeze(-1)), dim=-1)**2
        elif len(x.shape) == 4:
            C_points_rep = torch.repeat_interleave(
                torch.repeat_interleave(
                    torch.repeat_interleave(
                        C_points_torch.unsqueeze(0), 
                        x.shape[2], 
                        dim=0
                        ).unsqueeze(0), x.shape[1], dim=0).unsqueeze(0),
                    x.shape[0], dim=0)
            x_rep = torch.repeat_interleave(x.unsqueeze(-2), IMG_SIZE**2, dim=-2)
            d_arr = torch.norm(torch.div(C_points_rep - x_rep[...,:2], 1e-12 + ((torch.abs(x_rep[...,2]))**(0.5)).unsqueeze(-1)), dim=-1)**2
        elif len(x.shape) == 1:
            d_arr = torch.norm(torch.div(C_points_torch - x[:2], 1e-12 + ((torch.abs(x[2]))**(0.5)).unsqueeze(-1)), dim=-1)**2
        h_x_arr = 10.0 * torch.exp(-0.5 * d_arr)
    return h_x_arr

def get_measurement_fn(fn_name):

    MEASUREMENT_FN_LIST = {  
        "identity": identity_hfn,  
        "square": square_hfn,
        "relu":relu_hfn,
        "scaledsquare": scaled_square_hfn,
        "scaledcolsquare": scaled_square_col_hfn,
        #"scaledcol12square": scaled_square_col_12_hfn,
        "scaledcol30square": scaled_square_col_30_hfn,
        "scaledcol15square": scaled_square_col_15_hfn,
        "scaledcol3square": scaled_square_col_3_hfn,
        "scaledcubic": scaled_cubic_hfn,
        "cubic": cubic_hfn,
        "lincubic": lincubic_hfn,
        "highdim":highdim_psf_hfn,
        "abs": abs_hfn,
        "cart2sph3dmod": cart2sph3dmod_hfn,
        "cart2polar2d": cart2polar2d_hfn,
        "splice32": splice32_hfn,
        "splice31": splice31_hfn,
        "sigmoid": sigmoid_hfn
    }

    return MEASUREMENT_FN_LIST[fn_name.lower()]

