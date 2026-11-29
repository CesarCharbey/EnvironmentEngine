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
    float      seed;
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
        // Pluie : filament fin et discret avec tête légèrement plus lumineuse.
        float core = exp(-uv.x * uv.x * 8.5);
        float endFade = smoothstep(1.0, 0.20, abs(uv.y));
        float tail = mix(0.30, 1.0, uv.y * 0.5 + 0.5);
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
        mask = exp(-uv.x * uv.x * 5.0) * smoothstep(1.0, 0.10, abs(uv.y));
    } else if (fsIn.kind == 3) {
        // Voile de sable filamenteux adouci (aucun contour circulaire ni bord net).
        vec2  p       = uv * vec2(2.6, 3.8) + vec2(fsIn.seed * 17.3, fsIn.seed * 31.7);
        float w1      = 0.5 + 0.5 * sin(p.x + cos(p.y * 1.4));
        float w2      = 0.5 + 0.5 * cos(p.x * 2.1 - sin(p.y * 2.3));
        float wisps   = mix(0.45, 1.15, 0.65 * w1 + 0.35 * w2);
        float boxFade = smoothstep(1.0, 0.25, abs(uv.x)) * smoothstep(1.0, 0.25, abs(uv.y));
        mask = exp(-uv.x * uv.x * 2.5 - uv.y * uv.y * 2.8) * boxFade * wisps;
    } else if (fsIn.kind == 5) {
        // Rideau de trombe de pluie à stries verticales très douces.
        vec2  p       = uv * vec2(7.5, 1.8) + vec2(fsIn.seed * 23.1, fsIn.seed * 11.7);
        float streaks = 0.55 + 0.45 * sin(p.x + 0.6 * cos(p.y * 2.1));
        float wisps   = 0.65 + 0.35 * cos(p.x * 1.7 - p.y * 1.3);
        float boxFade = smoothstep(1.0, 0.22, abs(uv.x)) * smoothstep(1.0, 0.22, abs(uv.y));
        mask = exp(-uv.x * uv.x * 2.6 - uv.y * uv.y * 2.0) * boxFade * streaks * wisps;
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
