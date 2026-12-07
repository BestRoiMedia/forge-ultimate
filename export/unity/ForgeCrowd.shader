// Plays a Forge crowd bake: each vertex reads its position for the current frame from a
// texture, so hundreds of copies animate with GPU instancing and no skeletons.
// One unlit pass with its own simple lighting, so it runs in the built-in pipeline and URP.
Shader "Forge/Crowd"
{
    Properties
    {
        _MainTex ("Base Colour", 2D) = "white" {}
        _PosTex ("Positions (from the bake)", 2D) = "black" {}
        _NormTex ("Normals (from the bake)", 2D) = "gray" {}
        _Rows ("Rows per frame", Float) = 1
        _UseVertexColor ("Colour from vertices", Float) = 0
        _LightDir ("Light direction", Vector) = (0.35, 0.8, -0.45, 0)
        _Ambient ("Ambient", Range(0, 1)) = 0.45
        _Clip ("Clip: start frame, frames, fps, loop", Vector) = (0, 1, 15, 1)
        _TimeOffset ("Time offset", Float) = 0
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #pragma target 3.5
            #include "UnityCG.cginc"

            sampler2D _MainTex, _PosTex, _NormTex;
            float4 _PosTex_TexelSize, _LightDir;
            float _Rows, _UseVertexColor, _Ambient;
            float _ForgeCrowdTime; // set once per frame with Shader.SetGlobalFloat

            UNITY_INSTANCING_BUFFER_START(Props)
                UNITY_DEFINE_INSTANCED_PROP(float4, _Clip)
                UNITY_DEFINE_INSTANCED_PROP(float, _TimeOffset)
            UNITY_INSTANCING_BUFFER_END(Props)

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
                float2 lookup : TEXCOORD1;
                float4 color : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 normal : TEXCOORD1;
                float4 color : COLOR;
            };

            v2f vert(appdata v)
            {
                UNITY_SETUP_INSTANCE_ID(v);
                float4 clip = UNITY_ACCESS_INSTANCED_PROP(Props, _Clip);
                float frames = max(clip.y, 1.0);
                float t = max(0.0, (_ForgeCrowdTime + UNITY_ACCESS_INSTANCED_PROP(Props, _TimeOffset)) * clip.z);
                bool loops = clip.w > 0.5;
                float f = loops ? fmod(t, frames) : min(t, frames - 1.0);
                float f0 = floor(f);
                float f1 = loops ? fmod(f0 + 1.0, frames) : min(f0 + 1.0, frames - 1.0);
                float rowStep = _Rows * _PosTex_TexelSize.y;
                float2 a = v.lookup + float2(0.0, (clip.x + f0) * rowStep);
                float2 b = v.lookup + float2(0.0, (clip.x + f1) * rowStep);
                float blend = f - f0;
                float3 p = lerp(tex2Dlod(_PosTex, float4(a, 0, 0)).xyz, tex2Dlod(_PosTex, float4(b, 0, 0)).xyz, blend);
                // The normal image is a PNG, stored top row first; the position data is not.
                float3 n = lerp(tex2Dlod(_NormTex, float4(a.x, 1.0 - a.y, 0, 0)).xyz,
                                tex2Dlod(_NormTex, float4(b.x, 1.0 - b.y, 0, 0)).xyz, blend) * 2.0 - 1.0;
                n.x = -n.x; // Forge is right-handed, Unity is left-handed
                v2f o;
                o.pos = UnityObjectToClipPos(float4(p, 1.0));
                o.normal = UnityObjectToWorldNormal(normalize(n));
                o.uv = v.uv;
                o.color = v.color;
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 base = _UseVertexColor > 0.5 ? i.color.rgb : tex2D(_MainTex, i.uv).rgb;
                float light = _Ambient + (1.0 - _Ambient) * saturate(dot(normalize(i.normal), normalize(_LightDir.xyz)));
                return fixed4(base * light, 1.0);
            }
            ENDCG
        }
    }
}
