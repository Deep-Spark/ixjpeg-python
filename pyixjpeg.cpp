/* Copyright (c) 2025, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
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
*/

#include "pyixjpeg.h"
#include <cctype>

#define NVJPEG_BACKEND_HARDWARE 3
//#define PIPELINE_ENCODE

namespace pyixjpeg
{

Decoder::Decoder(size_t               device_padding,
                 size_t               host_padding,
                 int                  device_id,
                 int                  batch_size,
                 int                  max_cpu_threads,
                 size_t               max_image_size,
                 const outputFormat_t format,
                 bool                 use_default_stream)
    : device_allocator{&dev_malloc, &dev_free}
    , pinned_allocator{&host_malloc, &host_free}
    , device_id(device_id)
    , batch_size(batch_size)
    , max_cpu_threads(max_cpu_threads)
    , max_image_size(max_image_size)
{
    cudaDeviceProp props;
    CUDA(cudaGetDeviceProperties(&props, device_id));
    CUDA(cudaSetDevice(device_id));
    output_format           = format;  // static_cast<outputFormat_t>(format);
    output_format_internal  = static_cast<nvjpegOutputFormat_t>(static_cast<int>(output_format));
    nvjpegBackend_t backend = static_cast<nvjpegBackend_t>(NVJPEG_BACKEND_HARDWARE);
    handle                  = NULL;

    IXJPEG(nvjpegCreateEx(backend, &device_allocator, &pinned_allocator, NVJPEG_FLAGS_DEFAULT, &handle))
    IXJPEG(nvjpegJpegStateCreate(handle, &state))

    IXJPEG(nvjpegSetDeviceMemoryPadding(device_padding, handle))
    IXJPEG(nvjpegSetPinnedMemoryPadding(host_padding, handle))
    IXJPEG(nvjpegDecodeBatchedInitialize(handle, state, batch_size, max_cpu_threads, output_format_internal))
    if (use_default_stream)
        cuda_stream = NULL;
    else
        cudaStreamCreateWithFlags(&cuda_stream, 1);
}

Decoder::~Decoder()
{
    if (cuda_stream != NULL)
    {
        cudaStreamSynchronize(cuda_stream);
        cudaStreamDestroy(cuda_stream);
    }
    IXJPEG(nvjpegJpegStateDestroy(state))
    IXJPEG(nvjpegDestroy(handle))
}

int Decoder::get_device_id() const
{
    return device_id;
}
int Decoder::get_batch_size() const
{
    return batch_size;
}
outputFormat_t Decoder::get_output_format() const
{
    return output_format;
}

std::vector<int> Decoder::get_image_size(const std::string& data)
{
    const auto*               blob = (const unsigned char*)data.data();
    int                       nComponents;
    nvjpegChromaSubsampling_t subsampling;
    int                       widths[NVJPEG_MAX_COMPONENT];
    int                       heights[NVJPEG_MAX_COMPONENT];
    nvjpegGetImageInfo(handle, blob, data.length(), &nComponents, &subsampling, widths, heights);

    std::vector<int> shape{static_cast<int>(subsampling), heights[0], widths[0]};
    return shape;
}

int unchanged_h_mul[7][3] = {{2, 2, 2}, {2, 2, 2}, {2, 1, 1}, {2, 1, 1}, {0, 0, 0}, {0, 0, 0}, {2, 0, 0}};
int unchanged_w_mul[7][3] = {{2, 2, 2}, {2, 1, 1}, {2, 1, 1}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0}, {2, 0, 0}};
int h_mul[9][3] = {{2, 2, 2}, {2, 2, 2}, {2, 0, 0}, {2, 2, 2}, {2, 2, 2}, {2, 0, 0}, {2, 0, 0}, {2, 2, 0}, {2, 2, 0}};
int w_mul[9][3] = {{2, 2, 2}, {2, 2, 2}, {2, 0, 0}, {2, 2, 2}, {2, 2, 2}, {6, 0, 0}, {6, 0, 0}, {2, 4, 0}, {2, 4, 0}};

static inline void assign_memory(unsigned char*            start,
                                 nvjpegImage_t&            nv_image,
                                 nvjpegChromaSubsampling_t subsampling,
                                 outputFormat_t            fmt,
                                 int                       h0,
                                 int                       w0)
{
    int widths[NVJPEG_MAX_COMPONENT];
    int heights[NVJPEG_MAX_COMPONENT];
    heights[0]   = h0;
    widths[0]    = w0;
    int channels = 3;
    if(fmt ==  OUTPUT_YUV && subsampling != NVJPEG_CSS_420 && subsampling != NVJPEG_CSS_GRAY)
        subsampling = NVJPEG_CSS_420;//yuv output just support 420
    // printf("subsampling = %d\n", subsampling);
    for (int i = 0; i < channels; ++i)
    {
        heights[i] = h0 * unchanged_h_mul[subsampling][i] / 2;
        widths[i]  = w0 * unchanged_w_mul[subsampling][i] / 2;
    }

    if (fmt == OUTPUT_RGBI || fmt == OUTPUT_BGRI || fmt == OUTPUT_RGB || fmt == OUTPUT_BGR)
    {
        int th = heights[0];
        int tw = widths[0];
        for (int i = 0; i < channels; ++i)
        {
            heights[i] = th * h_mul[fmt][i] / 2;
            widths[i]  = tw * w_mul[fmt][i] / 2;
        }
    }
    else
    {
        for (int i = 0; i < channels; ++i)
        {
            heights[i] = heights[i] * h_mul[fmt][i] / 2;
            widths[i]  = widths[i] * w_mul[fmt][i] / 2;
        }
    }

    unsigned char* cur = start;
    for (int c = 0; c < channels; ++c)
    {
        nv_image.channel[c] = cur;
        nv_image.pitch[c]   = widths[c] * heights[c];
        if (nv_image.pitch[c] == 0)
            nv_image.channel[c] = nullptr;
        // printf("h: %d, w: %d, c:%d, cur: %p\n", heights[c], widths[c], c, cur);
        cur += nv_image.pitch[c];
    }
}

double Decoder::decode(const std::string& data, unsigned long long& addr)
{
    const auto*               blob = (const unsigned char*)data.data();
    int                       nComponents;
    nvjpegChromaSubsampling_t subsampling;
    int                       widths[NVJPEG_MAX_COMPONENT];
    int                       heights[NVJPEG_MAX_COMPONENT];

    nvjpegGetImageInfo(handle, blob, data.length(), &nComponents, &subsampling, widths, heights);
    if (!SupportedSubsampling(subsampling))
    {
        throw std::invalid_argument("nvjpeg: not supported subsampling");
    }

    int h = heights[0];
    int w = widths[0];

    size_t image_size = h * w * 3;
    if (max_image_size < image_size)
    {
        std::ostringstream ss;
        ss << "image too large: " << image_size << " > max image size " << max_image_size;
        throw std::invalid_argument(ss.str());
    }

    unsigned char* image = (unsigned char*)addr;

    nvjpegImage_t nv_image;

    for (size_t i = 1; i < NVJPEG_MAX_COMPONENT; i++)
    {
        nv_image.channel[i] = nullptr;
        nv_image.pitch[i]   = 0;
    }

    assign_memory(image, nv_image, subsampling, get_output_format(), heights[0], widths[0]);

    cudaStreamSynchronize(cuda_stream);

    cudaEvent_t startEvent = NULL, stopEvent = NULL;
    float       loopTime = 0;

    cudaEventCreate(&startEvent, 1);
    cudaEventCreate(&stopEvent, 1);
    cudaEventRecord(startEvent, cuda_stream);
    nvjpegDecode(handle, state, blob, data.length(), output_format_internal, &nv_image, cuda_stream);
    cudaEventRecord(stopEvent, cuda_stream);
    cudaEventSynchronize(stopEvent);
    cudaEventElapsedTime(&loopTime, startEvent, stopEvent);
    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);

    return static_cast<double>(loopTime);
    // return (unsigned long long)image;
}

double Decoder::batch_decode(const std::vector<std::string>&        data_list,
                             const std::vector<unsigned long long>& addr_list)
{
    if (data_list.size() != addr_list.size() || data_list.size() > static_cast<unsigned int>(batch_size))
    {
        throw std::invalid_argument(
            "batch_size does not equal data_list size, data_list size does not equals addr_list size");
    }

    std::vector<const unsigned char*> raw_inputs;      // reserve(batch_size);
    std::vector<size_t>               image_len_list;  // reserve(batch_size);
    // std::vector<unsigned long long> out_image_list;
    std::vector<nvjpegImage_t> nv_image_list;  // reserve(batch_size);

    raw_inputs.resize(batch_size);
    image_len_list.resize(batch_size);
    // out_image_list.reserve(batch_size);
    nv_image_list.resize(batch_size);
    int idx = 0;
    for (const auto& data : data_list)
    {
        raw_inputs[idx]     = (const unsigned char*)data.data();
        image_len_list[idx] = data.length();

        int                       nComponents;
        nvjpegChromaSubsampling_t subsampling;
        int                       widths[NVJPEG_MAX_COMPONENT];
        int                       heights[NVJPEG_MAX_COMPONENT];
        IXJPEG(nvjpegGetImageInfo(handle, raw_inputs[idx], data.length(), &nComponents, &subsampling, widths, heights))

        if (!SupportedSubsampling(subsampling))
        {
            throw std::invalid_argument("ixjpeg: not supported subsampling");
        }

        int h = heights[0];
        int w = widths[0];

        size_t image_size = h * w * 3;
        if (max_image_size < image_size)
        {
            std::ostringstream ss;
            ss << "image too large: " << image_size << " > max image size " << max_image_size;
            throw std::invalid_argument(ss.str());
        }

        nvjpegImage_t& nv_image = nv_image_list[idx];
        for (size_t i = 0; i < NVJPEG_MAX_COMPONENT; i++)
        {
            nv_image.channel[i] = nullptr;
            nv_image.pitch[i]   = 0;
        }
        unsigned char* image = (unsigned char*)addr_list[idx];
        assign_memory(image, nv_image, subsampling, get_output_format(), heights[0], widths[0]);
        ++idx;
    }
    cudaStreamSynchronize(cuda_stream);

    cudaEvent_t startEvent = NULL, stopEvent = NULL;
    float       loopTime = 0;

    cudaEventCreate(&startEvent, 1);
    cudaEventCreate(&stopEvent, 1);
    cudaEventRecord(startEvent, cuda_stream);
    IXJPEG(
        nvjpegDecodeBatched(handle, state, raw_inputs.data(), image_len_list.data(), nv_image_list.data(), cuda_stream))
    cudaEventRecord(stopEvent, cuda_stream);
    cudaEventSynchronize(stopEvent);
    cudaEventElapsedTime(&loopTime, startEvent, stopEvent);
    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);
    return static_cast<double>(loopTime);

    // return out_image_list;
}

static inline bool is_interleaved(nvjpegOutputFormat_t format)
{
    if (format == NVJPEG_OUTPUT_RGBI || format == NVJPEG_OUTPUT_BGRI)
        return true;
    else
        return false;
}

Encoder::Encoder(
                 int                  device_id,
                 bool                 use_default_stream)
    : device_allocator{&dev_malloc, &dev_free}
    , device_id(device_id)
{
    cudaDeviceProp props;

    CUDA(cudaSetDevice(device_id));
    CUDA(cudaGetDeviceProperties(&props, device_id));
    printf("Using GPU %d (%s, %d SMs, %d th/SM max, CC %d.%d, ECC %s)\n",
           device_id,
           props.name,
           props.multiProcessorCount,
           props.maxThreadsPerMultiProcessor,
           props.major,
           props.minor,
           props.ECCEnabled ? "on" : "off");

    nvjpegBackend_t backend = static_cast<nvjpegBackend_t>(NVJPEG_BACKEND_HARDWARE);
    handle                  = NULL;

    IXJPEG(nvjpegCreate(backend, &device_allocator, &handle));

    if (use_default_stream)
        cuda_stream = NULL;
    else
        cudaStreamCreateWithFlags(&cuda_stream, 1);

    IXJPEG(nvjpegEncoderStateCreate(handle, &state, cuda_stream));
    IXJPEG(nvjpegEncoderParamsCreate(handle, &encode_params, cuda_stream));

}

Encoder::~Encoder()
{
    if (cuda_stream != NULL)
    {
        cudaStreamSynchronize(cuda_stream);
        cudaStreamDestroy(cuda_stream);
    }
    IXJPEG(nvjpegEncoderStateDestroy(state))
    IXJPEG(nvjpegDestroy(handle))
}

int Encoder::EncodeOneRgb(const unsigned char* inData,
                             int                  dataLength,
                        jpegEncParam*             EncCfg,
                        std::string               sOutputPath,
                        nvjpegOutputFormat_t      inputFmt)
{
    int widths[NVJPEG_MAX_COMPONENT];
    int heights[NVJPEG_MAX_COMPONENT];

    widths[0]  = EncCfg->width;
    heights[0] = EncCfg->height;

    // Image buffers.
    unsigned char*       pBuffer       = NULL;

    char* vBuffer = NULL;
    CUDA(cudaMallocHost(&vBuffer, dataLength));
    memcpy(vBuffer, inData, dataLength);

    int buffsize = 0;
    unsigned int pitch[NVJPEG_MAX_COMPONENT];

    buffsize = widths[0]*heights[0]*3;
    pitch[0] = widths[0]*heights[0];
    pitch[1] = pitch[0];
    pitch[2] = pitch[0];

    if(buffsize <=0)
    {
        CUDA(cudaFreeHost(vBuffer));
        printf("%s %d  GetBufferParams failure! buffsize:%d\n", __func__, __LINE__, buffsize);
        return 1;
    }

    CUDA((cudaError_t)cudaMalloc(&pBuffer, buffsize));
    // printf("[%s %d] acl nSize:0x%lx, alloc buffsize:0x%x\n", __func__, __LINE__, nSize, buffsize);
    if (dataLength > buffsize)
    {
        CUDA(cudaFreeHost(vBuffer));
        CUDA(cudaFree(pBuffer));
        printf("%s %d line, size small dataLength:0x%x buffsize:0x%x\n", __func__, __LINE__, dataLength, buffsize);
        return 1;
    }

    if (pBuffer)
    {
        CUDA(cudaMemcpy((void*)pBuffer, vBuffer, dataLength, cudaMemcpyHostToDevice));
    }

    nvjpegImage_t imgdesc = {{pBuffer, pBuffer + pitch[0], pBuffer + pitch[0] + pitch[1], 0},
                             {(unsigned int)(is_interleaved(inputFmt)?widths[0]*3:widths[0]),
                              (unsigned int)widths[0],
                              (unsigned int)widths[0],
                              (unsigned int)0}};

    std::cout << "nvjpegEncodeImage: inputFmt:" << inputFmt<< " width:" <<widths[0]<<" heights:"<<heights[0]<< std::endl;
    IXJPEG(nvjpegEncodeImage( handle, state, encode_params, &imgdesc, (nvjpegInputFormat_t)inputFmt, widths[0], heights[0], cuda_stream));

    std::vector<unsigned char> obuffer;
    size_t                     length;
    IXJPEG(nvjpegEncodeRetrieveBitstream(handle, state, NULL, &length, cuda_stream));
    if (!length)
    {
        printf("encoder fail!\n");
        CUDA(cudaFree(pBuffer));
        return 1;
    }
    obuffer.resize(length);
    IXJPEG(nvjpegEncodeRetrieveBitstream(handle, state, obuffer.data(), NULL, cuda_stream));

    std::string output_filename = sOutputPath;

    std::cout << "Writing JPEG file: " << output_filename << std::endl;
    std::ofstream outputFile(output_filename.c_str(), std::ios::out | std::ios::binary);
    outputFile.write(reinterpret_cast<const char*>(obuffer.data()), static_cast<int>(length));

    outputFile.flush();
    outputFile.close();

    // Free memory
    CUDA(cudaFree(pBuffer));

    CUDA(cudaFreeHost(vBuffer));
    //printf("encode ok!\n");

    return 0;
}

int Encoder::EncodeOneYuv(const unsigned char*    inData,
                        int                       dataLength,
                        jpegEncParam*             EncCfg,
                        std::string               sOutputPath,
                        nvjpegChromaSubsampling_t subsampling,
                        nvjpegOutputFormat_t      inputFmt)
{
#ifndef PIPELINE_ENCODE
    unsigned int widths[NVJPEG_MAX_COMPONENT];
    unsigned int heights[NVJPEG_MAX_COMPONENT];
    heights[0] = EncCfg->height;
#endif
    // Image buffers.
    unsigned char*       pBuffer       = NULL;
    char* vBuffer = NULL;
    int buffsize = 0;
    unsigned int pitch[NVJPEG_MAX_COMPONENT];

    buffsize = get_buffer_params(EncCfg, widths, pitch, subsampling);
    if(dataLength != buffsize)
    {
        printf("%s %d  GetBufferParams failure! insize=%d config_size:%d\n", __func__, __LINE__, dataLength, buffsize);
        return 1;
    }

    CUDA(cudaMallocHost(&vBuffer, buffsize));
    memcpy(vBuffer, inData, buffsize);

    CUDA((cudaError_t)cudaMalloc(&pBuffer, buffsize));
        // printf("[%s %d] acl nSize:0x%lx, alloc buffsize:0x%x\n", __func__, __LINE__, nSize, buffsize);

    if (pBuffer)
    {
        CUDA(cudaMemcpy((void*)pBuffer, vBuffer, buffsize, cudaMemcpyHostToDevice));
    }

#ifndef PIPELINE_ENCODE
    nvjpegImage_t imgdesc = {{pBuffer, pBuffer + pitch[0], pBuffer + pitch[0] + pitch[1], 0},
                             {(unsigned int)widths[0],
                              (unsigned int)widths[1],
                              (unsigned int)widths[2],
                              (unsigned int)0}};

    IXJPEG(nvjpegEncodeYUV(handle, state, encode_params, &imgdesc, subsampling, widths[0], heights[0], cuda_stream));

    std::vector<unsigned char> obuffer;
    size_t                     length;
    IXJPEG(nvjpegEncodeRetrieveBitstream(handle, state, NULL, &length, cuda_stream));
    if (!length)
    {
        printf("encoder fail!\n");
        CUDA(cudaFree(pBuffer));
        return 1;
    }
    obuffer.resize(length);
    IXJPEG(nvjpegEncodeRetrieveBitstream(handle, state, obuffer.data(), NULL, cuda_stream));
#else
    jpegEncOutPut* OutPutInfo;
    OutPutInfo = (jpegEncOutPut*)malloc(sizeof(jpegEncOutPut));
    memset(OutPutInfo, 0x0, sizeof(jpegEncOutPut));

    cujpegDoEncoderPipeline(state, pBuffer, EncCfg, OutPutInfo, 1, false);
#endif

    std::string output_filename = sOutputPath;

    // std::cout << "Writing JPEG file: " << output_filename << std::endl;
    std::ofstream outputFile(output_filename.c_str(), std::ios::out | std::ios::binary);
#ifndef PIPELINE_ENCODE
    outputFile.write(reinterpret_cast<const char*>(obuffer.data()), static_cast<int>(length));
#else
    outputFile.write(reinterpret_cast<const char*>(OutPutInfo->jpegBuff), static_cast<int>(OutPutInfo->buffer_size));
    free(OutPutInfo->jpegBuff);//must release by user,which malloc in the ixjpeg library
    free(OutPutInfo);
#endif
    outputFile.flush();
    outputFile.close();

    // Free memory
    CUDA(cudaFree(pBuffer));

    CUDA(cudaFreeHost(vBuffer));
    //printf("encode ok!\n");

    return 0;
}

bool Encoder::is_packedformat(nvjpegOutputFormat_t format)
{
    if (format == NVJPEG_OUTPUT_RGBI || format == NVJPEG_OUTPUT_BGRI)
        return true;
    else
        return false;
}

unsigned int Encoder::nvSamplingtoImageFormat(nvjpegChromaSubsampling_t Subsampling)
{
    unsigned int ret = 0;

    switch (Subsampling)
    {
        case NVJPEG_CSS_420: ret = 0; break;
        case NVJPEG_CSS_422: ret = 1; break;
        case NVJPEG_CSS_440: ret = 2; break;
        case NVJPEG_CSS_444: ret = 3; break;
        case NVJPEG_CSS_GRAY: ret = 4; break;
        default: std::cout<<"invalid Subsampling:"<<Subsampling<<std::endl; break;
    }
    return ret;
}

nvjpegChromaSubsampling_t  Encoder::transferToNVsampling(const std::string& subSampling)
{
    nvjpegChromaSubsampling_t ret = NVJPEG_CSS_420;

    if (subSampling == "444")
    {
        ret = NVJPEG_CSS_444;
    }
    else if (subSampling == "422")
    {
        ret = NVJPEG_CSS_422;
    }
    else if (subSampling == "420")
    {
        ret = NVJPEG_CSS_420;
    }
    else if (subSampling == "440")
    {
        ret = NVJPEG_CSS_440;
    }
    else if (subSampling == "400")
    {
        ret = NVJPEG_CSS_GRAY;
    }
    else
    {
        std::cerr << "Unknown or unsupported subSampling: " << subSampling << std::endl;
        exit(1);
    }

    return ret;
}

int Encoder::transferOutputfmtToFramefmt(const std::string&outputFmt, nvjpegOutputFormat_t&nvOutputFmt)
{
    int frameFmt = 0;
    std::string inFmt(outputFmt);
    std::transform(inFmt.begin(), inFmt.end(), inFmt.begin(), ::tolower);
    if (inFmt == "yuv")
    {
        frameFmt = 0;
        nvOutputFmt = NVJPEG_OUTPUT_YUV;
    }
    else if(inFmt == "rgb" )
    {
        frameFmt = 0;
        nvOutputFmt = NVJPEG_OUTPUT_RGB;
    }
    else if(inFmt == "bgr" )
    {
        frameFmt = 0;
        nvOutputFmt = NVJPEG_OUTPUT_BGR;
    }
    else if(inFmt == "rgbi" )
    {
        frameFmt = 0;
        nvOutputFmt = NVJPEG_OUTPUT_RGBI;
    }
    else if(inFmt == "bgri" )
    {
        frameFmt = 0;
        nvOutputFmt = NVJPEG_OUTPUT_BGRI;
    }
    else if(inFmt == "nv12" || inFmt == "nv16")
    {
        frameFmt = 1;
        nvOutputFmt = NVJPEG_OUTPUT_YUV;
    }
    else if(inFmt == "nv21" || inFmt == "nv61")
    {
        frameFmt = 2;
        nvOutputFmt = NVJPEG_OUTPUT_YUV;
    }
    else
    {
        std::cerr << "Unknown or unsupported frameformat: " << outputFmt << std::endl;
        exit(1);
    }

    return frameFmt;
}

int Encoder::get_buffer_params(jpegEncParam* EncCfg, unsigned int* pWidths, unsigned int *pPitch, nvjpegChromaSubsampling_t subSampling)
{
    int bufferSize = 0;
    int width = 0,height=0;
    int frame_format = 0;

     if(EncCfg == nullptr)
        return -1;

    width = EncCfg->width;
    height =  EncCfg->height;
    frame_format = EncCfg->frame_format;
    pPitch[3] = 0;

    if(0 == frame_format)//planar
    {
        switch(subSampling)
        {
            case NVJPEG_CSS_444:
                pPitch[0] = width*height;
                pPitch[1] = width*height;
                pPitch[2] = width*height;
                pWidths[0] = width;
                pWidths[1] = width;
                pWidths[2] = width;
                bufferSize = width*height*3;
            break;
            case NVJPEG_CSS_422:
                pPitch[0] = width*height;
                pPitch[1] = width/2*height;
                pPitch[2] = width/2*height;
                pWidths[0] = width;
                pWidths[1] = width/2;
                pWidths[2] = width/2;
                bufferSize = width*height*2;
            break;
            case NVJPEG_CSS_420:
                pPitch[0] = width*height;
                pPitch[1] = width/2*height/2;
                pPitch[2] = width/2*height/2;
                pWidths[0] = width;
                pWidths[1] = width/2;
                pWidths[2] = width/2;
                bufferSize = width*height*3/2;
            break;
            case NVJPEG_CSS_440:
                pPitch[0] = width*height;
                pPitch[1] = width*height/2;
                pPitch[2] = width*height/2;
                pWidths[0] = width;
                pWidths[1] = width;
                pWidths[2] = width;
                bufferSize = width*height*2;
            break;
            case NVJPEG_CSS_GRAY:
                pPitch[0] = width*height;
                pPitch[1] = 0;
                pPitch[2] = 0;
                pWidths[0] = width;
                pWidths[1] = 0;
                pWidths[2] = 0;
                bufferSize = width*height;
            break;
            default:
                   std::cerr<<"unsupport format frame_format:"<<frame_format<<" subSampling:"<<subSampling<<std::endl;
                   return -1;
            break;
        }
    }
    else if(1 == frame_format || 2 ==frame_format)//semi planar nv12,nv21
    {
        switch(subSampling)
        {
            case NVJPEG_CSS_444:
                pPitch[0] = width*height;
                pPitch[1] = width*2*height;
                pPitch[2] = 0;
                pWidths[0] = width;
                pWidths[1] = width*2;
                pWidths[2] = 0;
                bufferSize = width*height*3;
            break;
            case NVJPEG_CSS_422:
                pPitch[0] = width*height;
                pPitch[1] = width*height;
                pPitch[2] = 0;
                pWidths[0] = width;
                pWidths[1] = width;
                pWidths[2] = 0;
                bufferSize = width*height*2;
            break;
            case NVJPEG_CSS_420:
                pPitch[0] = width*height;
                pPitch[1] = width*height/2;
                pPitch[2] = 0;
                pWidths[0] = width;
                pWidths[1] = width;
                pWidths[2] = 0;
                bufferSize = width*height*3/2;
            break;
            case NVJPEG_CSS_440:
                pPitch[0] = width*height;
                pPitch[1] = width*2*height/2;
                pPitch[2] = 0;
                pWidths[0] = width;
                pWidths[1] = width*2;
                pWidths[2] = 0;
                bufferSize = width*height*2;
            break;
            case NVJPEG_CSS_GRAY:
                pPitch[0] = width*height;
                pPitch[1] = 0;
                pPitch[2] = 0;
                pWidths[0] = width;
                pWidths[1] = 0;
                pWidths[2] = 0;
                bufferSize = width*height;
            break;
            default:
                   std::cerr<<"unsupport format frame_format:"<<frame_format<<" subSampling:"<<subSampling<<std::endl;
                   return -1;
            break;
        }
    }
    else if(frame_format >=3 && frame_format <=6 && subSampling == NVJPEG_CSS_422)
    {
        pPitch[0] = width*2*height;
        pPitch[1] = 0;
        pPitch[2] = 0;
        pWidths[0] = width*2;
        pWidths[1] = 0;
        pWidths[2] = 0;
        bufferSize = width*height*2;
    }
    else if(frame_format == 7 && subSampling == NVJPEG_CSS_444)
    {
        pPitch[0] = width*3*height;
        pPitch[1] = 0;
        pPitch[2] = 0;
        pWidths[0] = width*3;
        pWidths[1] = 0;
        pWidths[2] = 0;
        bufferSize = width*height*3;
    }
    else
    {
       std::cerr<<"unsupport format frame_format:"<<frame_format<<" subSampling:"<<subSampling<<std::endl;
       return -1;
    }

    //printf("frame_format:%d subSampling:%d bufferSize=%d pPitch[0]=%d pPitch[1]=%d pPitch[2]=%d \n",
    //        frame_format, subSampling, bufferSize, pPitch[0], pPitch[1], pPitch[2]);
    EncCfg->buffer_size = bufferSize;
    return bufferSize;
}

int Encoder::encode(py::array_t<unsigned char>& input, const std::string& output, int width, int height, const std::string&srcFmt, const std::string& subSampling, int quality)
{
    // 获取 buffer 信息需要持有 GIL
    py::buffer_info buf = input.request();
    int dataLength = buf.size;
    unsigned char* inData = static_cast<unsigned char*>(buf.ptr);

    // 手动释放 GIL，以便后续耗时操作不阻塞 Python 解释器
    py::gil_scoped_release release;

    nvjpegChromaSubsampling_t nvSampling;
    nvjpegOutputFormat_t nvSrcFmt;
    int frameFmt = 0;
    jpegEncParam EncCfg;
    memset(&EncCfg, 0x0, sizeof(jpegEncParam));
    frameFmt = transferOutputfmtToFramefmt(srcFmt, nvSrcFmt);
    EncCfg.width        = width;
    EncCfg.height       = height;
    EncCfg.frame_rate   = 30;
    EncCfg.frame_format = frameFmt;
    EncCfg.quality = quality;
    IXJPEG(cujpegEncoderParamsSetFrameFormat(encode_params, frameFmt, cuda_stream));
    IXJPEG(nvjpegEncoderParamsSetQuality(encode_params, EncCfg.quality, cuda_stream));

    if( NVJPEG_OUTPUT_YUV == nvSrcFmt)
    {
        nvSampling = transferToNVsampling(subSampling);
        EncCfg.image_format = nvSamplingtoImageFormat(nvSampling);
        EncodeOneYuv(inData, dataLength, &EncCfg ,output, nvSampling, nvSrcFmt);
    }
    else
    {
        EncCfg.image_format = 0;
        EncodeOneRgb(inData, dataLength, &EncCfg ,output, nvSrcFmt);
    }

    return 0;
}

namespace py = pybind11;

PYBIND11_MODULE(_Pyixjpeg, m)
{
    py::enum_<nvjpegChromaSubsampling_t>(m, "subsampling")
        .value("YUV_444", nvjpegChromaSubsampling_t::NVJPEG_CSS_444)
        .value("YUV_422", nvjpegChromaSubsampling_t::NVJPEG_CSS_422)
        .value("YUV_420", nvjpegChromaSubsampling_t::NVJPEG_CSS_420)
        .value("YUV_440", nvjpegChromaSubsampling_t::NVJPEG_CSS_440)
        .value("YUV_411", nvjpegChromaSubsampling_t::NVJPEG_CSS_411)
        .value("YUV_410", nvjpegChromaSubsampling_t::NVJPEG_CSS_410)
        .value("GRAY", nvjpegChromaSubsampling_t::NVJPEG_CSS_GRAY)
        .value("UNKNOWN", nvjpegChromaSubsampling_t::NVJPEG_CSS_UNKNOWN)  //;
        .export_values();
    py::enum_<outputFormat_t> out_format(m, "output_format", py::arithmetic());
    out_format.value("UNCHANGED", outputFormat_t::OUTPUT_UNCHANGED)
        .value("YUV", outputFormat_t::OUTPUT_YUV)
        .value("Y", outputFormat_t::OUTPUT_Y)
        .value("RGB", outputFormat_t::OUTPUT_RGB)
        .value("BGR", outputFormat_t::OUTPUT_BGR)
        .value("RGBI", outputFormat_t::OUTPUT_RGBI)
        .value("BGRI", outputFormat_t::OUTPUT_BGRI)
        .value("NV12", outputFormat_t::OUTPUT_NV12)
        .value("NV21", outputFormat_t::OUTPUT_NV21)
        .value("FORMAT_MAX", outputFormat_t::OUTPUT_FORMAT_MAX)  //;
        .export_values();

    py::class_<Decoder> Decoder(m, "Decoder");
    Decoder
        .def(py::init<size_t, size_t, int, int, int, size_t, const outputFormat_t, bool>(),
             py::return_value_policy::take_ownership,
             R"docdelimiter(
                    Initialize ixjpeg batch decoder.
                    Parameters:
                        device_padding: int
                        host_padding: int
                        device_id: int
                        bath_size: int,
                        max_cpu_threads: int
                        max_image_size: int
                )docdelimiter",
             py::arg("device_padding")     = 0,
             py::arg("host_padding")       = 0,
             py::arg("device_id")          = 0,
             py::arg("batch_size")         = 1,
             py::arg("max_cpu_threads")    = 8,
             py::arg("max_image_size")     = 3840 * 2160 * 3,
             py::arg("output_format")      = outputFormat_t::OUTPUT_RGBI,
             py::arg("use_default_stream") = false)
        .def("get_image_size",
             &Decoder::get_image_size,
             py::call_guard<py::gil_scoped_release>(),
             R"docdelimiter(
                    Get image size.
                    Parameters:
                        data: string, image bytes
                    Returns:
                        [subsampling, height, width]
                )docdelimiter",
             py::arg("data"))
        .def("decode",
             &Decoder::decode,
             py::call_guard<py::gil_scoped_release>(),
             py::return_value_policy::take_ownership,
             R"docdelimiter(
                    Decode image
                    Parameters:
                        data: string, image bytes
                        addr: unsigned long long, gpu address
                    Returns:
                        gpu address
                )docdelimiter",
             py::arg("data"),
             py::arg("addr"))
        .def("batch_decode",
             &Decoder::batch_decode,
             py::call_guard<py::gil_scoped_release>(),
             py::return_value_policy::take_ownership,
             R"docdelimiter(
                    Decode list of images to list of torch cuda tensor.
                    Parameters:
                        data: List[string], list of image bytes
                    Returns:
                        list of image cuda tensor in HWC foramt.
                )docdelimiter",
             py::arg("data"),
             py::arg("addr_list"))
        .def("get_device_id", &Decoder::get_device_id, py::return_value_policy::take_ownership)
        .def("get_output_format", &Decoder::get_output_format, py::return_value_policy::take_ownership);
    py::class_<Encoder> Encoder(m, "Encoder");
    Encoder
        .def(py::init<int, bool>(),
             py::return_value_policy::take_ownership,
             R"docdelimiter(
                    Initialize ixjpeg encoder.
                    Parameters:
                        device_id: int
                        use_default_stream:bool
                )docdelimiter",
             py::arg("device_id")          = 0,
             py::arg("use_default_stream") = false)
        .def("encode",
             &Encoder::encode,
             py::return_value_policy::take_ownership,
             R"docdelimiter(
                    Encode image
                    Parameters:
                        input: numpy array, unsigned char buffer data
                        output: string, dst jpeg patch
                        width: int, image width
                        height: int, image height
                        subSampling: string, image sampling foramt such 420 and so on
                        srcFmt: string, image frame forate such as yuv,nv12,nv21 and so on
                        quality: int, jpeg encode quality
                )docdelimiter",
             py::arg("input"),
             py::arg("output"),
             py::arg("width"),
             py::arg("height"),
             py::arg("srcFmt"),
             py::arg("subSampling") = "420",
             py::arg("quality") = 70);
}

}  // namespace pyixjpeg
