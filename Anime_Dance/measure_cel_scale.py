"""Measure the animated character torso independent of frame bounds."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import mediapipe as mp


def lengths(image, detector):
    w,h=image.size
    image.thumbnail((440,560),Image.Resampling.LANCZOS)
    base=Image.new('RGB',(640,640),(248,237,228))
    base.paste(image,((640-image.width)//2,(640-image.height)//2),image)
    result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.asarray(base)))
    if not result.pose_landmarks:
        return None
    view=np.array([(p.x,p.y,p.visibility) for p in result.pose_landmarks[0]])
    world=np.array([(p.x,p.y,p.z) for p in result.pose_world_landmarks[0]])
    shoulder=[11,12]
    hip=[23,24]
    delta=view[shoulder,:2].mean(axis=0)-view[hip,:2].mean(axis=0)
    axis=world[shoulder].mean(axis=0)-world[hip].mean(axis=0)
    foreshorten=np.linalg.norm(axis[:2])/max(1e-4,np.linalg.norm(axis))
    reliability=float(min(view[shoulder+hip,2]))
    if reliability<.40:
        return None
    image_factor=min(image.width/w,image.height/h)
    return {"torso":float(np.linalg.norm(delta)*640/image_factor/max(.75,foreshorten)),
            "visibility":reliability}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for param in ('source','model','output'):
        parser.add_argument(param,type=Path)
    args=parser.parse_args()
    options=mp.tasks.vision.PoseLandmarkerOptions(
       base_options=mp.tasks.BaseOptions(model_asset_buffer=args.model.read_bytes()),
       min_pose_detection_confidence=.35
    )
    frames=json.loads((args.source/'frames.json').read_text())
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        info=[]
        for frame in frames:
            with Image.open(args.source/'cels'/frame['file']) as image:
                info.append(lengths(image.crop(tuple(frame['art_box'])),detector))
    args.output.write_text(json.dumps(info),encoding='utf-8')
    print(f'Measured {sum(x is not None for x in info)}/{len(info)} poses')


if __name__=='__main__':
    main()
