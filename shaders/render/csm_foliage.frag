#version 460 core
//  shaders/render/csm_foliage.frag                                     [DEV 2]
//  Alpha-test profondeur pour les ombres portées CSM de la végétation texturée.
#include "common/global_ubo.glsl"

layout(binding = TEX_FoliageAlbedoAtlas) uniform sampler2D uFoliageAlbedoAtlas;

in vec2 vUv;

void main() {
    if (texture(uFoliageAlbedoAtlas, vUv).a < 0.42) discard;
}
