{
  "variables": {
    "use_cuda%": 0
  },
  "targets": [
    {
      "target_name": "tinytensor_node",
      "sources": [ "src/addon.cpp" ],
      "include_dirs": [
        "<!@(node -p \"require('node-addon-api').include\")",
        "../../include"
      ],
      "libraries": [
        "-L../../build",
        "-ltinytensor_cpu"
      ],
      "conditions": [
        [
          "use_cuda==1",
          {
            "libraries": [
              "-L../../build",
              "-ltinytensor_cuda"
            ]
          }
        ]
      ],
      "cflags_cc!": [ "-fno-exceptions" ],
      "defines": [ "NAPI_CPP_EXCEPTIONS" ]
    }
  ]
}
