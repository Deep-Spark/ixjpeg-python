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

def create_parser():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", required=True, help = "Path to single image or directory of images")
    parser.add_argument("-b", default=1, type=int, help = "Decode images from input by batches of specified size")
    parser.add_argument("-devid", required=True, type=int, help = "Which device to use for decoding")
    parser.add_argument("-o", help = "Write decoded images as BMPs to this directory")
    parser.add_argument("-batched", action="store_true", help = "Use batched interface")
    parser.add_argument("-fmt", required=True, help = "nvJPEG output format for decoding. One of [rgb, rgbi, bgr, bgri, yuv, unchanged, nv12, nv21]")
    return parser

def check_args(args):

    return

def read_input(input_path):
    import os
    file_list = []
    name_list = []

    # 检查输入路径是文件还是目录
    if os.path.isfile(input_path):
        # 单个文件处理
        if input_path.lower().endswith(('.jpg', '.jpeg')):
            file_list.append(input_path)
            # 获取文件名（不含路径和扩展名）
            base_name = os.path.basename(input_path)
            name = os.path.splitext(base_name)[0]
            name_list.append(name)
    else:
        # 目录处理
        if not input_path.endswith("/"):
            input_path += "/"
        try:
            files = os.listdir(input_path)
            for f in files:
                lowerf = f.lower()
                if lowerf.endswith(".jpg"):
                    file_list.append(input_path + f)
                    name_list.append(f[:-4])
                elif lowerf.endswith(".jpeg"):
                    file_list.append(input_path + f)
                    name_list.append(f[:-5])
        except OSError as e:
            print(f"Error reading directory: {e}")

    return file_list, name_list

def read_next_batch(file_list, name_list, total_processed, batch_size, decoder):
    #print("batch_size = {:d} total_processed = {:d} total_len = {:d}".format(batch_size, total_processed, len(file_list)))
    list_size = len(file_list)
    bin_list = []
    decode_name_list = []
    i = 0
    j = total_processed
    k = 0
    if(total_processed > list_size):
        return i, bin_list, decode_name_list

    while i < batch_size and j < list_size:
        with open(file_list[j], "rb") as f:
            bin_list.append(f.read())
        decode_name_list.append(name_list[j])
        j += 1
        k += 1
        info = decoder.get_image_size(bin_list[i])
        subsampling = info[0]
        if subsampling > 6:
            bin_list.pop()
            decode_name_list.pop()
            continue
        i += 1

    left_nums = batch_size - i
    i = 0
    n = 0
    while n < left_nums and j == list_size:
        with open(file_list[i], "rb") as f:
            bin_list.append(f.read())
        decode_name_list.append(name_list[i])
        info = decoder.get_image_size(bin_list[n])
        subsampling = info[0]
        if subsampling > 6 and i > 0:
            bin_list.pop()
            decode_name_list.pop()
            continue
        n += 1

    return k, bin_list, decode_name_list

def get_image_out_size(h, w, subsampling, fmt):
    from _Pyixjpeg import output_format
    uh_mul = [[2, 2, 2],       #YUV444
              [2, 2, 2],       #YUV422
              [2, 2, 2],       #YUV420
              [2, 2, 2],       #YUV440
              [0, 0, 0],       #YUV411
              [0, 0, 0],       #YUV410
              [2, 0, 0]]       #GRAY

    uw_mul = [[2, 2, 2],       #YUV444
              [2, 2, 2],       #YUV422
              [2, 2, 2],       #YUV420
              [2, 2, 2],       #YUV440
              [0, 0, 0],       #YUV411
              [0, 0, 0],       #YUV410
              [2, 0, 0]]       #GRAY

    h_mul = [ [2, 2, 2],       #UNCHANGED
              [2, 1, 1],       #YUV
              [2, 0, 0],       #Y
              [2, 2, 2],       #RGB
              [2, 2, 2],       #BGR
              [2, 0, 0],       #RGBI
              [2, 0, 0],       #BGRI
              [2, 2, 0],       #NV12
              [2, 2, 0] ]      #NV21
    w_mul = [ [2, 2, 2],       #UNCHANGED 
              [2, 1, 1],       #YUV
              [2, 0, 0],       #Y
              [2, 2, 2],       #RGB
              [2, 2, 2],       #BGR
              [6, 0, 0],       #RGBI
              [6, 0, 0],       #BGRI
              [2, 4, 0],       #NV12
              [2, 4, 0] ]      #NV21
    out_size = 0
    heights = [0, 0, 0]
    widths = [0, 0, 0]
    for i in range(0, 3):
        heights[i] = h * uh_mul[subsampling][i] / 2
        widths[i] = w * uw_mul[subsampling][i] / 2
    if fmt == output_format.RGB or fmt == output_format.BGR:
        th = heights[0]
        tw = widths[0]
        for i in range(0, 3):
            heights[i] = th * h_mul[fmt][i] / 2
            widths[i] = tw * w_mul[fmt][i] / 2
    else:
        for i in range(0, 3):
            heights[i] = heights[i] * h_mul[fmt][i] / 2
            widths[i] = widths[i] * w_mul[fmt][i]   / 2
    out_size = 0
    channels = [];
    channels.append([h,w])
    for i in range(0, 3):
        heights[i] = int(heights[i])
        widths[i] = int(widths[i])
    for i in range(0, 3):
        out_size += heights[i] * widths[i]
        channels.append([heights[i], widths[i]])
    return int(out_size), channels

def prepare_tensor(file_bin_list, decoder):
    tensor_list = []
    channels_info = []
    import torch
    dev_id = "cuda:" + str(decoder.get_device_id())
    #print("tensor device: ", dev_id)
    dev = torch.device(dev_id)
    for fb in file_bin_list:
        info = decoder.get_image_size(fb)
        #print("subsampling, height, width", info)
        subsampling, h, w = info[0], info[1], info[2]
        if(subsampling > 6 or subsampling < 0):
            print("error image info!")
            continue
        image_out_size, channel_info = get_image_out_size(h, w, subsampling, decoder.get_output_format())
        channels_info.append(channel_info)
        #print("image output size: {:d}".format(image_out_size))
        dev_tensor = torch.cuda.ByteTensor(image_out_size, device=dev)
        tensor_list.append(dev_tensor)

    return tensor_list, channels_info

def get_output_format(fmt_name, o_fmt):
    fmt_dict = {"unchanged":o_fmt.UNCHANGED,"yuv":o_fmt.YUV,"rgb":o_fmt.RGB,"bgr":o_fmt.BGR,"rgbi":o_fmt.RGBI,"bgri":o_fmt.BGRI,"nv12":o_fmt.NV12,"nv21":o_fmt.NV21};
    if fmt_name in fmt_dict:
        return fmt_dict[fmt_name]
    else:
        print("supported output format only: unchanged, yuv, rgb, bgr, rgbi, bgri, nv12, nv21");

    return None

def write_yuv(out_path, tensor, channels):
    import struct
    f = open(out_path, "wb")
    bs = tensor.cpu().detach().numpy()
    offset = 0
    for c in channels[1:]:
        for i in range(0, int(c[0] * c[1])):
            f.write(bs[offset + i])
        offset += c[0] * c[1]
    f.close()
    return

def write_bmp(out_path, tensor, channels, interleaved, fmt):
    import struct
    from _Pyixjpeg import output_format as o_fmt
    bs = tensor.cpu().detach().numpy()
    height = channels[0][0]
    width = channels[0][1]
    extra_bytes = (4 - ((width * 3) % 4)) % 4
    padded_size = (width * 3 + extra_bytes) * height
    headers = [padded_size + 54, 0, 54, 40, width, height, 1572865, 0, padded_size, 0, 0, 0, 0]
    f = open(out_path, "wb")
    f.write(struct.pack("<H", 19778))
    for i in range(0, 13):
        f.write(struct.pack("<L", int(headers[i])))
    if interleaved:
        y = height
        while y > 0:
            y -= 1
            x = 0
            while x < width:
                base = (y * width + x) * 3
                for i in range(0, 3):
                    pos =  2 - i
                    f.write(bs[base + pos])
                x += 1
            for i in range(0, extra_bytes):
                f.write(struct.pack("<B", 0))
    else:
        step = height * width
        y = height
        while y > 0:
            y -= 1
            x = 0
            while x < width:
                offset = y * width + x
                for i in range(0, 3):
                    pos = 2 - i
                    f.write(bs[step * (pos) + offset])
                x += 1
            for i in range(0, extra_bytes):
                f.write(struct.pack("<B", 0))
     
    f.close()
    return
    

def write_file(fmt, path, tensor, channels):
    from _Pyixjpeg import output_format as o_fmt
    out_path = ""
    if fmt == o_fmt.RGB or fmt == o_fmt.BGR:
        out_path = path + ".bmp"
        write_bmp(out_path, tensor, channels, False, fmt)
    elif fmt == o_fmt.RGBI or fmt == o_fmt.BGRI:
        out_path = path + ".bmp"
        write_bmp(out_path, tensor, channels, True, fmt)
    else:
        out_path = path + ".yuv"
        write_yuv(out_path, tensor, channels)

    return

def write_images(out_path, fmt, tensor_list, channels_info, name_list):
    import os

    # 检查是否是单文件模式
    is_single_file = len(tensor_list) == 1

    if is_single_file:
        # 单文件模式：输出路径可以是文件路径或目录
        if os.path.isdir(out_path):
            # 如果是目录，添加文件名
            if not out_path.endswith("/"):
                out_path += "/"
            write_file(fmt, out_path + name_list[0], tensor_list[0], channels_info[0])
        else:
            # 如果是文件路径，直接使用
            write_file(fmt, out_path, tensor_list[0], channels_info[0])
    else:
        # 多文件模式：输出路径必须是目录
        if not os.path.isdir(out_path):
            print(out_path, " is not directory")
            return

        if not out_path.endswith("/"):
            out_path += "/"

        for i in range(len(tensor_list)):
            write_file(fmt, out_path + name_list[i], tensor_list[i], channels_info[i])

    return

def process_images(args, file_list, name_list):
    from _Pyixjpeg import Decoder
    from _Pyixjpeg import output_format
    fmt = get_output_format(args.fmt, output_format)
    if fmt is None:
        return
    import torch
    decoder = Decoder(device_id=args.devid, batch_size=args.b, output_format=fmt, max_image_size=7280*7680*3)
    total_len=len(file_list)
    total_processed = 0
    test_time = 0
    real_decode_time = 0
    real_delta_time = 0
    delta_time = 0
    import time

    while (total_processed < total_len):
        process_nums,file_bin_list, decode_name_list = read_next_batch(file_list, name_list, total_processed, args.b, decoder)
        tensor_list, channels_info = prepare_tensor(file_bin_list, decoder)
        addr_list = [t.data_ptr() for t in tensor_list]
        if args.batched:
            tmp_time = time.time()
            real_delta_time = decoder.batch_decode(file_bin_list, addr_list)
            delta_time = time.time() - tmp_time
        else:
            real_delta_time = 0
            sz = len(file_bin_list)
            tmp_time = time.time()
            for idx in range(0, sz):
                real_delta_time += decoder.decode(file_bin_list[idx], addr_list[idx])
            delta_time = time.time() - tmp_time

        total_processed += process_nums
        test_time += delta_time
        real_decode_time += real_delta_time

        if args.o != None:
            write_images(args.o, fmt, tensor_list, channels_info, decode_name_list)

        print("batch decode fps: {:.0f}, decode image number: {:d}, decode time: {:.2f} ms".format(args.b  * 1000 / real_delta_time, args.b, real_delta_time))

    print("total decode fps: {:.0f}, decode image number: {:d}, decode time: {:2f} ms".format(total_processed * 1000 /real_decode_time, total_processed, real_decode_time))
    return

if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    print(args)
    check_args(args)
    file_list, name_list = read_input(args.i)
    if len(file_list) != 0:
        process_images(args, file_list, name_list)
    else:
        print("no input images")