#version 460 core
//  shaders/render/lightning_bolt.frag                                  [DEV 2]
//  Shading HDR additif de l'arc d'éclair : cœur plasma blanc-bleu + halo
//  électrique, occultation Reverse-Z contre scene.depth, fondu d'émergence sous
//  le nuage et atténuation partielle par le brouillard de pluie.
#include "common/global_ubo.glsl"
#include "render/atmo_common.glsl"
#include "render/sky_lighting.glsl"

layout(binding = TEX_SceneDepth) uniform sampler2D uSceneDepth;

uniform float uCloudBottom;

in VS_OUT {
    vec2  uv;
    vec3  worldPos;
    float linearDepth;
    float coreRatio;
    float intensity;
} fsIn;

layout(location = 0) out vec4 oColor;

void main() {
    vec2  screenUv = gl_FragCoord.xy * uEnv.viewportSize.zw;
    float sceneD   = textureLod(uSceneDepth, screenUv, 0.0).r;
    float terrainFade = 1.0;
    if (!envIsSky(sceneD)) {
        float diff = envLinearDepth(sceneD) - fsIn.linearDepth;
        if (diff <= -2.0) discard;
        terrainFade = smoothstep(-2.0, 8.0, diff);
    }

    float d   = abs(fsIn.uv.x);
    float cap = smoothstep(1.0, 0.82, abs(fsIn.uv.y));

    float core  = exp(-pow(d / fsIn.coreRatio, 2.0) * 2.4);
    float inner = exp(-pow(d / (fsIn.coreRatio * 3.8), 2.0) * 1.6);
    float outer = exp(-d * d * 4.5);

    vec3 boltCol = vec3(0.95, 0.98, 1.0) * (core  * 28.0)
                 + vec3(0.48, 0.70, 1.0) * (inner * 5.0)
                 + vec3(0.32, 0.50, 1.0) * (outer * 1.4);

    // L'arc émerge progressivement de la base du nuage au lieu d'être coupé net.
    float cloudEmerge = smoothstep(uCloudBottom + 450.0, uCloudBottom - 50.0, fsIn.worldPos.y);

    // Légère atténuation dans la brume de pluie (reste très perçant).
    vec3  toPos  = fsIn.worldPos - envCameraPosition();
    float dist   = length(toPos);
    vec3  rayDir = dist > 1e-4 ? toPos / dist : vec3(0.0, 1.0, 0.0);
    float fogAtt = exp(-max(WeatherFogOpticalDepth(dist, rayDir.y), 0.0) * 0.30);

    vec3 color = boltCol * fsIn.intensity * cap * terrainFade * cloudEmerge * fogAtt;
    oColor = vec4(min(color, vec3(65000.0)), 1.0);
}
