"""Stabilize apparent character size using the measured shoulder-to-hip span."""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

from measure_cel_scale import lengths
from render_2d_cels import extract_cells
from render_phrase import head_height


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","fix","model"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    source=json.loads((args.base/'frames.json').read_text(encoding='utf-8'))
    motion=json.loads((args.fix/'body-scale.json').read_text(encoding='utf-8'))
    target=json.loads((args.fix/'target.json').read_text(encoding='utf-8'))['index']
    replacement,_=next(extract_cells(args.fix/f'cel-{target:03}-native.png',rows=1,columns=1))
    old=source[target]
    center,new_height=head_height(replacement)
    old_height=old['figure_height']*old['display_scale']
    cut_x=round(1024-center)
    cut_y=1600-replacement.height
    if cut_x<0 or cut_y<0 or cut_x+replacement.width>2048:
        raise ValueError('Replacement drawing exceeds the aligned cel canvas')
    board=Image.new('RGBA',(2048,1728))
    board.alpha_composite(replacement,(cut_x,cut_y))
    (args.fix/'cels').mkdir(exist_ok=True)
    board.save(args.fix/'cels'/old['file'],compress_level=2)
    old.update(art_box=[cut_x,cut_y,cut_x+replacement.width,1600],center=center,
               figure_height=new_height,display_scale=old_height/new_height,
               source='native_single_cel')
    options=mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=args.model.read_bytes()),
        min_pose_detection_confidence=.35)
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        motion[target]=lengths(replacement,detector)

    spans=np.array([r['display_scale']*m['torso'] if m else np.nan
                    for r,m in zip(source,motion,strict=True)])
    typical=np.nanmedian(spans)
    good=np.isfinite(spans)&(spans>.72*typical)&(spans<1.30*typical)
    pos=np.arange(len(source))
    log_spans=np.interp(pos,pos[good],np.log(spans[good]))
    neighboring=cv2.GaussianBlur(log_spans.reshape(1,-1),(7,1),1.25)[0]
    confidence=np.array([m['visibility'] if m else .5 for m in motion])
    weight=np.where(good,np.clip((confidence-.4)*1.45,.35,.84),0)
    estimate=weight*log_spans+(1-weight)*neighboring
    factors=np.clip(np.exp(np.log(typical)-estimate),.86,1.16)
    for row,factor,measurement in zip(source,factors,motion,strict=True):
        row['scale_correction']=round(float(factor),6)
        row['display_scale']*=float(factor)
    before=np.quantile(spans[good],[.1,.5,.9])
    after=np.quantile((spans*factors)[good],[.1,.5,.9])
    print('Reliable body estimates:',int(good.sum()))
    print('Shoulder-to-hip p10 / median / p90 (screen pixels):')
    print('Before',np.round(before,1),'After',np.round(after,1))
    (args.fix/'frames.json').write_text(json.dumps(source,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
