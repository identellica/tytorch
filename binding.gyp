{
  "targets": [
    {
      "target_name": "tytorch_native",
      "sources": [
        "src/native/addon.cpp",
        "src/native/tensor.cpp"
      ],
      "include_dirs": [
        "<!@(node -p \"require('node-addon-api').include\")",
        "/opt/homebrew/lib/python3.11/site-packages/torch/include",
        "/opt/homebrew/lib/python3.11/site-packages/torch/include/torch/csrc/api/include"
      ],
      "libraries": [
        "-L/opt/homebrew/lib/python3.11/site-packages/torch/lib",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10"
      ],
      "cflags!": ["-fno-exceptions"],
      "cflags_cc!": ["-fno-exceptions"],
      "xcode_settings": {
        "GCC_ENABLE_CPP_EXCEPTIONS": "YES",
        "CLANG_CXX_LIBRARY": "libc++",
        "MACOSX_DEPLOYMENT_TARGET": "10.15",
        "OTHER_CPLUSPLUSFLAGS": [
          "-std=c++17",
          "-stdlib=libc++"
        ],
        "OTHER_LDFLAGS": [
          "-Wl,-rpath,/opt/homebrew/lib/python3.11/site-packages/torch/lib"
        ]
      },
      "defines": [
        "NAPI_DISABLE_CPP_EXCEPTIONS"
      ],
      "conditions": [
        [
          "OS=='mac'",
          {
            "cflags+": ["-fvisibility=hidden"],
            "xcode_settings": {
              "GCC_SYMBOLS_PRIVATE_EXTERN": "YES"
            }
          }
        ]
      ]
    }
  ]
}
