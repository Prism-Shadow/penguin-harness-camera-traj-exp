// SHA-256 digests published with the pinned upstream releases.
export type Artifact = { file: string; sha256: string };
type PlatformAssets = Partial<
  Record<"uv" | "ffmpeg" | "ffprobe" | "blender", Artifact>
>;
export const sources = {
  uv: "https://github.com/astral-sh/uv/releases/download/0.11.28/",
  video:
    "https://github.com/eugeneware/ffmpeg-static/releases/download/b6.1.1/",
  blender: "https://download.blender.org/release/Blender4.5/",
};
const platforms: Record<string, PlatformAssets> = {
  "linux-x64": {
    uv: {
      file: "uv-x86_64-unknown-linux-gnu.tar.gz",
      sha256:
        "e490a6464492183c5d4534a5527fb4440f7f2bb2f228162ad7e4afe076dc0224",
    },
    ffmpeg: {
      file: "ffmpeg-linux-x64.gz",
      sha256:
        "bfe8a8fc511530457b528c48d77b5737527b504a3797a9bc4866aeca69c2dffa",
    },
    ffprobe: {
      file: "ffprobe-linux-x64.gz",
      sha256:
        "25d9b6ccb05e3d9de9e04e31e2506d8dd7f9f0418981965ac6df12e8d3afd067",
    },
    blender: {
      file: "blender-4.5.17-linux-x64.tar.xz",
      sha256:
        "b7d09d1aa7c346fed1e56390e815dbf1589d47324734fbad9e2007fe75ca0b8d",
    },
  },
  "linux-arm64": {
    uv: {
      file: "uv-aarch64-unknown-linux-gnu.tar.gz",
      sha256:
        "03e9fe0a81b0718d0bc84625de3885df6cc3f89a8b6af6121d6b9f6113fb6533",
    },
    ffmpeg: {
      file: "ffmpeg-linux-arm64.gz",
      sha256:
        "754a678672298bc68156adff58aa7385a592c2b30b1d0ae8750c45c915c4bac0",
    },
    ffprobe: {
      file: "ffprobe-linux-arm64.gz",
      sha256:
        "2ab6aba60ee84412dff9188720703376cb4e7aaf7e0b5e43aa8249f2acae5bf8",
    },
  },
  "darwin-x64": {
    uv: {
      file: "uv-x86_64-apple-darwin.tar.gz",
      sha256:
        "2ad79983127ffca7d77b77ce6a24278d7e4f7b817a1acf72fea5f8124b4aac5e",
    },
    ffmpeg: {
      file: "ffmpeg-darwin-x64.gz",
      sha256:
        "929b375c1182d956c51f7ac25e0b2b0411fb01f6f407aa15c9758efeb4242106",
    },
    ffprobe: {
      file: "ffprobe-darwin-x64.gz",
      sha256:
        "d4da574d6e2e197bd259b47d69cf262df9e312af24ad960444f6d806d3d4c186",
    },
    blender: {
      file: "blender-4.5.17-macos-x64.dmg",
      sha256:
        "52aacbe2adcde47d49634e48ae8097eab740a5522fb2c5ab76721753cb92cbba",
    },
  },
  "darwin-arm64": {
    uv: {
      file: "uv-aarch64-apple-darwin.tar.gz",
      sha256:
        "33540eb7c883ab857eff79bd5ac2aa31fe27b595abecb4a9c003a2c998447232",
    },
    ffmpeg: {
      file: "ffmpeg-darwin-arm64.gz",
      sha256:
        "8923876afa8db5585022d7860ec7e589af192f441c56793971276d450ed3bbfa",
    },
    ffprobe: {
      file: "ffprobe-darwin-arm64.gz",
      sha256:
        "d986a8ec7b030899fe66a8a288ed809a3543338705a3ce178cfb85869c5d80be",
    },
    blender: {
      file: "blender-4.5.17-macos-arm64.dmg",
      sha256:
        "42e93c32d8c7a2eff057139de332fbab029ba21d08163b14269e7c342163e406",
    },
  },
  "win32-x64": {
    uv: {
      file: "uv-x86_64-pc-windows-msvc.zip",
      sha256:
        "0a23463216d09c6a72ff80ef5dc5a795f07dc1575cb84d24596c2f124a441b7b",
    },
    ffmpeg: {
      file: "ffmpeg-win32-x64.gz",
      sha256:
        "8883a3dffbd0a16cf4ef95206ea05283f78908dbfb118f73c83f4951dcc06d77",
    },
    ffprobe: {
      file: "ffprobe-win32-x64.gz",
      sha256:
        "f309e6223ad89d2fe54bccd420a7709b66fd27540674e92309578ed491a43c8d",
    },
    blender: {
      file: "blender-4.5.17-windows-x64.zip",
      sha256:
        "282b9bfc14065d6341c0d70d83992f80bde09d99e0099bff260c94bbec93803d",
    },
  },
  "win32-arm64": {
    uv: {
      file: "uv-aarch64-pc-windows-msvc.zip",
      sha256:
        "3248109afad3ec59baad299d324ff53de17e2d9a3b3e21580ffd26744b11e036",
    },
    blender: {
      file: "blender-4.5.17-windows-arm64.zip",
      sha256:
        "300c2e1e4fb5c2bb8eefcc843169690e2787bd9495b38589d780bc37b5de7b72",
    },
  },
};
export const assets: PlatformAssets =
  platforms[process.platform + "-" + process.arch] ?? {};
