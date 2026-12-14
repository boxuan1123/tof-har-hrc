# -*- coding: utf-8 -*-
"""
Created on Wed Jun 12 19:19:52 2024

@author: ZHANG
"""

import numpy as np
CACHE_FILE_wb_74 = 'matrix_wb_74_cache.npy'
CACHE_FILE_h_74 = 'matrix_h_74_cache.npy'
CACHE_FILE_wb_57 = 'matrix_wb_57_cache.npy'
CACHE_FILE_h_57 = 'matrix_h_57_cache.npy'

locations_wb_74  = np.load(CACHE_FILE_wb_74)
locations_h_74  = np.load(CACHE_FILE_h_74)
locations_wb_57  = np.load(CACHE_FILE_wb_57)
locations_h_57  = np.load(CACHE_FILE_h_57)
point_checking_1  = np.load('point_checking1.npy')
point_checking_2  = np.load('point_checking2.npy')