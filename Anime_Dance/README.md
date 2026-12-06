# Anime Dance

一支根据原片动作和配乐制作的 2D 舞蹈动画。最终版以独立透明画稿合成，1920×1080 的旧版预览与 3840×2160 的最终渲染脚本一并保留。

## 最终版本

- 20.60 秒、3840×2160、60 FPS，154 张独立动作稿。
- 舞蹈姿势按原视频时码排帧。每个画面只合成一张角色画稿。
- 每张稿使用 2048×1728 的画布，地面线在 y=1600。抬起的脚保留离地高度。
- 全片沿用同一支撑脚基线，头顶到基线的合成高度统一为 1608 像素。举手的画格按发顶测量，并为最高的手势保留画面空间。
- [十段分镜](assets/storyboard/dance-timeline.json)和[画稿时码、尺寸与来源](assets/storyboard/cel-timing.json)随工程提供。

## 本地复现

需要 Python 3.10 或更新版本、FFmpeg，以及安装了 Pillow、NumPy 和 OpenCV 的工作环境。

```powershell
python -m pip install pillow numpy opencv-python
python render_direct_hires.py local-assets/delivery local-assets/delivery/dance-poses.json "原片或带音轨的视频.mp4" local-assets/dance-2d-4k60.mp4
```

`local-assets/delivery` 需要有 `frames.json`、`dance-poses.json` 和 `cels/` 下的独立 PNG 画稿。仓库附带与最终版对应的画稿时码清单。原片、原声、参考图、人物模型、逐帧图、画稿和含原声成片来自本地项目素材，均保存在本地。

更新画稿后，可先重新计算合成比例。以下示例会用新清单替换本地交付清单，再运行上面的渲染命令。

```powershell
python lock_framing.py local-assets/delivery local-assets/delivery local-assets/framing.json
Copy-Item local-assets/framing.json local-assets/delivery/frames.json
```

## 其他制作入口

- `track_dance.py` 用本地 MediaPipe 姿态模型从原始帧提取关节数据。
- `bake_dance.py` 在 Blender 内将关节数据写入骨骼。
- `prepare_hires_cels.py` 在已有角色画稿和本地放大结果的基础上准备透明画稿。
- `index.html` 是早期 Three.js 角色与时码预览，安装依赖后可通过 `npm run preview` 打开。视频最终版使用 Python 合成。
