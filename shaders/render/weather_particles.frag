#version 460 core
//  shaders/render/weather_particles.frag                               [DEV 2]
//  Shading analytique des particules météo dans scene.color (HDR pré-multiplié),
//  avec occlusion et fondu doux (soft particles) contre la profondeur Reverse-Z.
#include "common/global_ubo.glsl"

layout(binding = TEX_GBufferDepth) uniform sampler2D uGDepth;
layout(binding = TEX_SceneDepth)   uniform sampler2D uSceneDepth;

in VS_OUT {
    vec2       uv;
    vec3       color;
    float      alpha;
    float      linearDepth;
    float      softRange;
    float      splashProgress;
    flat int   kind;
} fsIn;

layout(location = 0) out vec4 oColor;

void main() {
    vec2  screenUv = gl_FragCoord.xy * uEnv.viewportSize.zw;
    // Reverse-Z : la plus grande valeur entre G-Buffer et scene.depth (qui inclut l'eau) est la plus proche.
    float sceneD   = max(textureLod(uGDepth, screenUv, 0.0).r, textureLod(uSceneDepth, screenUv, 0.0).r);
    float soft     = 1.0;
    if (!envIsSky(sceneD)) {
        float sceneLin = envLinearDepth(sceneD);
        float diff     = sceneLin - fsIn.linearDepth;
        if (diff <= 0.0) discard;
        if (fsIn.softRange > 0.0) soft = smoothstep(0.0, fsIn.softRange, diff);
    }

    vec2  uv   = fsIn.uv;
    float r2   = dot(uv, uv);
    float mask = 0.0;

    if (fsIn.kind == 0) {
        // Pluie : trait effilé avec tête légèrement plus lumineuse.
        float core = exp(-uv.x * uv.x * 4.5);
        float endFade = smoothstep(1.0, 0.25, abs(uv.y));
        float tail = mix(0.35, 1.0, uv.y * 0.5 + 0.5);
        mask = core * endFade * tail;
    } else if (fsIn.kind == 1) {
        // Neige : flocon doux avec léger relief cristallin 6 branches.
        if (r2 > 1.0) discard;
        float r       = sqrt(r2);
        float angle   = atan(uv.y, uv.x);
        float crystal = 0.90 + 0.10 * cos(6.0 * angle);
        mask = smoothstep(1.0, 0.12, r / crystal);
    } else if (fsIn.kind == 2) {
        // Grain de sable : petite strie portée par le vent.
        mask = exp(-uv.x * uv.x * 4.0) * smoothstep(1.0, 0.10, abs(uv.y));
    } else if (fsIn.kind == 3) {
        // Volute de sable : bouffée atmosphérique très douce.
        if (r2 > 1.0) discard;
        float r = sqrt(r2);
        mask = exp(-r2 * 2.8) * smoothstep(1.0, 0.35, r);
    } else {
        // Micro-splash : couronne / gerbe qui s'ouvre vers le haut.
        if (uv.y < -0.5) discard;
        float ringR = mix(0.20, 0.80, fsIn.splashProgress);
        float ring  = exp(-pow((abs(uv.x) - ringR) / 0.25, 2.0));
        float arc   = exp(-pow((uv.y - (0.35 - 0.5 * ringR)) / 0.35, 2.0));
        mask = ring * arc * smoothstep(1.0, 0.4, abs(uv.x));
    }

    float a = clamp(fsIn.alpha * mask * soft, 0.0, 0.95);
    if (a < 1e-3) discard;
    oColor = vec4(fsIn.color * a, a);
}
