#version 460 core
//  shaders/render/gbuffer_terrain.frag                                 [DEV 2]
//  Variante standard sans discard : active early_fragment_tests sur le terrain opaque.
layout(early_fragment_tests) in;
#include "render/gbuffer_terrain_common.glsl"
