"""Assemble six source-timed 2D phrases and the final hip action."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from render_2d_cels import extract_cells
from render_phrase import BODY, CUES, bounded_flow, head_height, pose_at

FPS = 60
LENGTH = 20.6
DENSITY = 2
OUTPUT_FACTOR = 3


def sheets(directory):
    times = json.loads((directory/'cues.json').read_text())
    for index, stamps in enumerate(times, 1):
        images = [im for im, _ in extract_cells(directory/f'cels-{index}.png', rows=4)]
        yield np.asarray(stamps), images
    parent = directory.parent
    final = [im for im, _ in extract_cells(parent/'phrase-cels.png', rows=4)][:22]
    yield CUES[:22], final
    hips = [im for im, _ in extract_cells(parent/'hip-cels.png')]
    yield np.linspace(19.35,20.56,len(hips)), hips


def prepare(groups):
    result = []
    for stamps, images in groups:
        if len(stamps) != len(images):
            raise ValueError('Each time cue needs a matching drawing')
        measure = [head_height(im) for im in images]
        scale = 550/median(height for _, height in measure)
        for t, image, (center, _) in zip(stamps, images, measure, strict=True):
            factor = scale*DENSITY
            image = image.resize((round(image.width*factor),round(image.height*factor)),
                                 Image.Resampling.LANCZOS)
            result.append((t, image, round(BODY[0]*DENSITY/2-center*factor),
                           655*DENSITY-image.height))
    return result


def root_track(path,times):
    frames=json.loads(path.read_text(encoding='utf-8'))['frames']
    x=np.asarray([(r['pixels_normalized'][23][0]+r['pixels_normalized'][24][0])/2 for r in frames])
    x=cv2.GaussianBlur(x.reshape(1,-1),(13,1),2.4)[0]
    t=[row['seconds'] for row in frames]
    offset=np.interp(times,t,x)
    return np.clip((offset-offset[0])*410,-125,125)


def render(plates, times, offsets, pipe):
    base=Image.new('RGB',(1280*OUTPUT_FACTOR,720*OUTPUT_FACTOR),'#f3eade')
    ImageDraw.Draw(base).rectangle((0,620*OUTPUT_FACTOR,base.width,base.height),fill='#e9ddce')
    base=np.asarray(base)
    shadow=Image.new('L',(240*OUTPUT_FACTOR,90*OUTPUT_FACTOR))
    ImageDraw.Draw(shadow).ellipse((30*OUTPUT_FACTOR,30*OUTPUT_FACTOR,210*OUTPUT_FACTOR,51*OUTPUT_FACTOR),fill=58)
    shadow=np.asarray(shadow.filter(ImageFilter.GaussianBlur(8*OUTPUT_FACTOR)),dtype=np.float32)[:,:,None]/255
    shadow_rgb=np.array((87,59,50),dtype=np.float32)
    stamps = [entry[0] for entry in plates]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid_x,grid_y=np.meshgrid(np.arange(BODY[0]*DENSITY,dtype=np.float32),
                              np.arange(BODY[1]*DENSITY,dtype=np.float32))
    @lru_cache(maxsize=2)
    def plate(index):
        _, image, x, y = plates[index]
        box = Image.new('RGBA',(BODY[0]*DENSITY,BODY[1]*DENSITY))
        box.alpha_composite(image,(x,y))
        prem = np.asarray(box).copy()
        prem[:,:,:3] = np.rint(prem[:,:,:3]*(prem[:,:,3:4]/255)).astype(np.uint8)
        return prem

    previous=-1
    for t,offset in zip(times,offsets,strict=True):
        k=min(len(plates)-2,max(0,np.searchsorted(stamps,t,side='right')-1))
        a,b=stamps[k:k+2]
        ratio=float(np.clip((t-a)/(b-a),0,1))
        left,right=plate(k),plate(k+1)
        if k != previous:
            if k % 32 == 0:
                print(f'Rendering at {t:.2f}s',flush=True)
            small=[cv2.resize(im,BODY,interpolation=cv2.INTER_AREA).astype(np.float32)
                   for im in (left,right)]
            flow=[cv2.resize(item,(BODY[0]*DENSITY,BODY[1]*DENSITY),interpolation=cv2.INTER_LINEAR)*DENSITY
                  for item in bounded_flow(dis,*small)]
            previous=k
        source, movement, amount=(left,flow[0],ratio) if ratio<.5 else (right,flow[1],1-ratio)
        # Do not blend drawings. Warp the closest fully drawn silhouette alone.
        cel=cv2.remap(source,grid_x-movement[:,:,0]*amount,grid_y-movement[:,:,1]*amount,
                      cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        cel=cv2.resize(cel,(BODY[0]*OUTPUT_FACTOR,BODY[1]*OUTPUT_FACTOR),interpolation=cv2.INTER_CUBIC)
        canvas=base.copy()
        shift=round(offset*OUTPUT_FACTOR)
        left=(1280-BODY[0])*OUTPUT_FACTOR//2+shift
        shadow_x=520*OUTPUT_FACTOR+shift
        shadow_y=616*OUTPUT_FACTOR
        patch=canvas[shadow_y:shadow_y+shadow.shape[0],shadow_x:shadow_x+shadow.shape[1]]
        patch[:]=np.rint(patch*(1-shadow)+shadow_rgb*shadow).astype(np.uint8)
        patch=canvas[:,left:left+cel.shape[1]]
        alpha=cel[:,:,3:4].astype(np.uint16)
        below=(patch.astype(np.uint16)*(255-alpha)+127)//255
        patch[:]=np.minimum(cel[:,:,:3].astype(np.uint16)+below,255).astype(np.uint8)
        pipe.write(canvas.tobytes())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('art','poses','audio','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(4)
    plates=prepare(sheets(args.art))
    times=np.arange(round(LENGTH*FPS))/FPS
    offsets=root_track(args.poses,times)
    temp=args.output.with_stem(args.output.stem+'.tmp')
    command=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','3840x2160',
             '-framerate',str(FPS),'-i','pipe:0','-i',str(args.audio),'-map','0:v:0','-map','1:a:0',
             '-t',str(LENGTH),'-c:v','libx264','-threads','6','-preset','veryfast','-crf','15',
             '-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(temp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        render(plates,times,offsets,encoder.stdin)
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit('Encode failed')
    temp.replace(args.output)
    print(f'{len(plates)} drawings / {len(times)} frames')


if __name__=='__main__':
    main()
