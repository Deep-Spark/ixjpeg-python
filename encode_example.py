# Copyright (c) 2025, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may
# not use this file except in compliance with the License. You may obtain
# a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import numpy as np
import cv2

'''
# sample cmd:
# yuv encode demo: python3 encode_example.py -i 420.yuv -o ~/output/myyuv.jpg -width 1920 -height 1088 -sub 420 -fmt nv12
# brg encode demo: python3 encode_example.py -i 1.jpg -o ~/output/test.jpg  -fmt bgr
'''


def create_parser():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", required=True, help = "Path to single jpeg or yuv file")
    parser.add_argument("-o", required=True, help = "Write encoded image as jpeg use this name ")
    parser.add_argument("-fmt", required=True, help = "src data format such as:yuv,nv12,nv21,bgr,rgb")
    parser.add_argument("-devid", type=int, help = "Which device to use for decoding")
    parser.add_argument("-width", type=int, help = "yuv image width")
    parser.add_argument("-height", type=int, help = "yuv image height")
    parser.add_argument("-sub", help = "subSampling such as:420,422,444,400,yuv encode need set")
    parser.add_argument("-q", type=int,help = "quality encode quality such as:1~100")
    return parser

def process_images(args):
    from _Pyixjpeg import Encoder

    if args.devid is None:
        args.devid =0

    encoder = Encoder(device_id=args.devid, use_default_stream=False)

    rgb_fmt=('rgb', 'bgr', 'rgbi', 'bgri')
    yuv_fmt=('yuv', 'nv12', 'nv21')

    if args.q is None:
        enq = 70
    else:
        enq = args.q

    if args.fmt.lower() in rgb_fmt:#input is jpg file
        cv_np = cv2.imread(args.i)
        imgsize=cv_np.shape
        img_chw = cv_np.transpose((2, 0, 1)).reshape(-1, 3)
        encoder.encode(img_chw, args.o, imgsize[1], imgsize[0],'bgr', quality=enq)

    elif args.fmt.lower() in yuv_fmt:#input is yuv file
        shape_height = 0
        shape_width = 0
        if args.sub.lower() == '420' :
            shape_height = args.height*3//2
            shape_width  = args.width
        elif args.sub.lower() == '422' :
            shape_height = args.height*2
            shape_width  = args.width

        if shape_height == 0 or shape_width == 0:
            print("input subsample unsupport")
            return

        dtype = np.uint8
        data = np.fromfile(args.i, dtype)
        yuvdata = data.reshape(shape_height, shape_width)
        encoder.encode(yuvdata, args.o, args.width, args.height, args.fmt, args.sub, quality=enq)

    return

if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    process_images(args)