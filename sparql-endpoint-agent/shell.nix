{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = [ pkgs.python312 pkgs.uv ];
  shellHook = ''
    export UV_PYTHON=${pkgs.python312}/bin/python3
    # native wheels (numpy, onnxruntime used by sparql-llm/fastembed) need these on NixOS
    export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}:$LD_LIBRARY_PATH
    export PYDANTIC_AI_NO_BANNER=1
  '';
}
