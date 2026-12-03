{
  description = "FormaLM development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";

      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };

      cuda = pkgs.cudaPackages_13_2;

      cudaLibs = with cuda; [
        cuda_nvrtc
        cuda_cudart
        libcublas
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          pkg-config
          cuda.cuda_nvcc
          clang
          mold
        ] ++ cudaLibs;

        CUDARC_CUDA_VERSION = "13020";
        CUDA_PATH = "${cuda.cuda_nvcc}";

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath cudaLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
