/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // Default 3, RGB

#define NUM_CHANNELS_INPUT_DATA 3
#define METALLIC_OFFSET 0
#define ROUGHNESS_OFFSET 1
#define TRANSMISSION_OFFSET 2

#define NUM_CHANNELS_EXTRA_DATA 12
#define DEPTH_OFFSET 0
#define ALPHA_OFFSET 1
#define NORMAL_OFFSET 2
#define REFLECTANCE_OFFSET 5
#define DIFFUSE_OFFSET 8
#define WEIGHT_OFFSET 11
// #define MEDIAN_WEIGHT_OFFSET 7

#define K_LAYERS 2 // Default 1, number of layers for the Gaussian rasterization
#define BLOCK_X 16
#define BLOCK_Y 16

#endif