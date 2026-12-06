"""Render original 2D drawings at output size with no limb or contour warping."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from render_2d_cels import extract_cells
from render_phrase import CUES, head_height
from render_continuous_full import root_track

SIZE = 3840, 2160
SCALE = 3
FLOOR = 1965
DURATION = 20.6


def sheets(art):
    groups = json.loads((art / 'cues.json').read_text())
    for i, stamps in enumerate(groups, 1):
        if i == 1:
            images = [im for half in (1,2) for im,_ in
                      extract_cells(art / f'opening-hd-{half}.png')]
        else:
            images = [im for im,_ in extract_cells(art / f'cels-{i}.png', rows=4)]
        yield stamps, images
    parent = art.parent
    ending = [im for im,_ in extract_cells(parent / 'phrase-cels.png', rows=4)][:22]
    yield list(CUES[:22]), ending
    hips = [im for im,_ in extract_cells(parent / 'hip-cels.png')]
    yield np.linspace(19.35,20.56,len(hips)), hips


def playlist(art):
    stamps, cels = [], []
    for times, images in sheets(art):
        if len(images) != len(times):
            raise ValueError('The cel sheet does not match its time cues')
        bounds = [head_height(im) for im in images]
        scale = 550*SCALE/median(height for _,height in bounds)
        stamps.extend(times)
        cels.extend((im,center,scale) for im,(center,_) in zip(images,bounds,strict=True))
    return np.asarray(stamps), cels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('art','poses','audio','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--enhanced', type=Path, required=True)
    args=parser.parse_args()
    stamps, cels=playlist(args.art)
    times=np.arange(round(DURATION*30))/30
    shift=root_track(args.poses,times)
    back=Image.new('RGB',SIZE,'#f3eade')
    ImageDraw.Draw(back).rectangle((0,1860,3840,2160),fill='#e9ddce')
    shadow=Image.new('RGBA',(720,270))
    ImageDraw.Draw(shadow).ellipse((90,90,630,153),fill=(87,59,50,58))
    shadow=shadow.filter(ImageFilter.GaussianBlur(24))

    @lru_cache(maxsize=2)
    def sprite(index):
        cel, center, scale=cels[index]
        with Image.open(args.enhanced / f'cel-{index:03}.png') as source:
            restored = source.convert('RGB')
        if restored.size != (cel.width*2, cel.height*2):
            raise ValueError(f'Restored cel {index} has unexpected dimensions')
        original = cel.convert('RGB').resize(restored.size, Image.Resampling.LANCZOS)
        # Make the softer original drawings receive more restoration.
        strength = float(np.interp(scale, [4.8, 7.4], [.56, .93]))
        result = Image.blend(original, restored, strength)
        result.putalpha(cel.getchannel('A').resize(restored.size, Image.Resampling.LANCZOS))
        return result.resize((round(cel.width*scale),round(cel.height*scale)),
                             Image.Resampling.LANCZOS),round(center*scale)

    command=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','3840x2160',
             '-framerate','30','-i','pipe:0','-i',str(args.audio),'-map','0:v:0','-map','1:a:0',
             '-t',str(DURATION),'-vf','fps=60','-c:v','libx264','-preset','veryfast','-crf','14',
             '-threads','6','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart']
    temp=args.output.with_stem(args.output.stem+'.tmp')
    with subprocess.Popen([*command,str(temp)],stdin=subprocess.PIPE) as encoder:
        for t,x in zip(times,shift,strict=True):
            i=int(np.clip(np.searchsorted(stamps,t,side='right')-1,0,len(cels)-1))
            cel,center=sprite(i)
            x=round(x*SCALE)
            canvas=back.copy()
            canvas.paste(shadow,(1560+x,1848),shadow)
            canvas.paste(cel,(1920+x-center,FLOOR-cel.height),cel)
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit('4K encode failed')
    temp.replace(args.output)
    print(f'{len(cels)} source drawings across {len(times)*2} output frames')


if __name__=='__main__':
    main()
