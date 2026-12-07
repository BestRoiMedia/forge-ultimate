// Draws a Forge environment package in Unity's built-in render pipeline: vertex colour times
// an optional base colour texture, lit from both sides (leaves and grass are single sheets),
// with shadows, and a wind sway for materials that ask for it.
Shader "Forge/Environment"
{
    Properties
    {
        _MainTex ("Base Colour", 2D) = "white" {}
        _UseTex ("Use texture", Float) = 0
        _Wind ("Wind: x, z, strength, unused", Vector) = (1, 0, 0, 0)
        _RootShade ("Darken toward the root", Range(0, 1)) = 0
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Cull Off
        CGPROGRAM
        #pragma surface surf Forge vertex:vert addshadow fullforwardshadows
        #pragma multi_compile_instancing
        #pragma target 3.0

        sampler2D _MainTex;
        float _UseTex;
        float4 _Wind;
        float _RootShade;

        struct Input
        {
            float2 uv_MainTex;
            float4 color : COLOR;
        };

        // The same light on either face of a sheet, softened so the unlit side is not black.
        half4 LightingForge(SurfaceOutput s, half3 lightDir, half atten)
        {
            half facing = abs(dot(s.Normal, lightDir));
            half4 c;
            c.rgb = s.Albedo * _LightColor0.rgb * ((facing * 0.8 + 0.2) * atten);
            c.a = 1;
            return c;
        }

        void vert(inout appdata_full v)
        {
            // Grass shades itself near the ground. Plants are modelled with the root at the origin.
            if (_RootShade > 0)
                v.color.rgb *= lerp(1.0 - _RootShade, 1.0, saturate(v.vertex.y / 0.22));
            if (_Wind.z > 0)
            {
                // Plants are modelled with their root at the origin, so height above the root is y.
                float3 world = mul(unity_ObjectToWorld, float4(0, 0, 0, 1)).xyz;
                float gust = sin(_Time.y * 1.6 + world.x * 0.55 + world.z * 0.35) * 0.6 + sin(_Time.y * 3.1 + world.x * 1.3) * 0.25 + 0.5;
                float bend = _Wind.z * 0.35 * v.vertex.y * v.vertex.y * gust;
                v.vertex.x += _Wind.x * bend;
                v.vertex.z += _Wind.y * bend;
            }
        }

        void surf(Input IN, inout SurfaceOutput o)
        {
            fixed3 c = IN.color.rgb;
            if (_UseTex > 0.5) c *= tex2D(_MainTex, IN.uv_MainTex).rgb;
            o.Albedo = c;
        }
        ENDCG
    }
    FallBack "Diffuse"
}
