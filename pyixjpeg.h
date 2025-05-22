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

#include <cuda_runtime.h>
#include <nvjpeg.h>
#include "ixjpeg.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <fstream>
#include <iostream>
#include <sstream>

namespace py = pybind11;

namespace pyixjpeg
{

#define CUDA(a)                                                                                                        \
    {                                                                                                                  \
        cudaError_t _e = a;                                                                                            \
        if (_e != cudaSuccess)                                                                                         \
        {                                                                                                              \
            throw cuda_error(_e);                                                                                      \
        }                                                                                                              \
    }

#define IXJPEG(a)                                                                                                      \
    {                                                                                                                  \
        nvjpegStatus_t _e = (a);                                                                                       \
        if (_e != NVJPEG_STATUS_SUCCESS)                                                                               \
        {                                                                                                              \
            std::cout << "IXJPEG failure: '#" << _e << "' at " << __FILE__ << ":" << __LINE__ << std::endl;            \
            exit(1);                                                                                                   \
        }                                                                                                              \
    }

class cuda_error : std::exception
{
public:
    /**
    Create exception from error code.
    */
    explicit cuda_error(cudaError_t error)
        : code(error)
    {
    }

    /**
    Text description of error.
    */
    const char* what() const noexcept override { return cudaGetErrorString(code); }

private:
    cudaError_t code;
};

inline bool SupportedSubsampling(const nvjpegChromaSubsampling_t& subsampling)
{
    switch (subsampling)
    {
        case NVJPEG_CSS_444:
        case NVJPEG_CSS_440:
        case NVJPEG_CSS_422:
        case NVJPEG_CSS_420:
        case NVJPEG_CSS_411:
        case NVJPEG_CSS_410:
        case NVJPEG_CSS_GRAY: return true;
        default: return false;
    }
}

inline bool SupportedOutputFormat(const nvjpegOutputFormat_t& format)
{
    switch (format)
    {
        case NVJPEG_OUTPUT_UNCHANGED:
        case NVJPEG_OUTPUT_YUV:
        case NVJPEG_OUTPUT_Y:
        case NVJPEG_OUTPUT_RGB:
        case NVJPEG_OUTPUT_BGR:
        case NVJPEG_OUTPUT_RGBI:
        case NVJPEG_OUTPUT_BGRI: return true;
        default: return false;
    }
}

int dev_malloc(void** p, size_t s)
{
    return (int)cudaMalloc(p, s);
}

int dev_free(void* p)
{
    return (int)cudaFree(p);
}

int host_malloc(void** p, size_t s, unsigned int f)
{
    return (int)cudaHostAlloc(p, s, f);
}

int host_free(void* p)
{
    return (int)cudaFreeHost(p);
}

typedef enum
{
    // return decompressed image as it is - write planar output
    OUTPUT_UNCHANGED = 0,
    // return planar luma and chroma, assuming YCbCr colorspace
    OUTPUT_YUV = 1,
    // return luma component only, if YCbCr colorspace,
    // or try to convert to grayscale,
    // writes to 1-st channel of nvjpegImage_t
    OUTPUT_Y = 2,
    // convert to planar RGB
    OUTPUT_RGB = 3,
    // convert to planar BGR
    OUTPUT_BGR = 4,
    // convert to interleaved RGB and write to 1-st channel of nvjpegImage_t
    OUTPUT_RGBI = 5,
    // convert to interleaved BGR and write to 1-st channel of nvjpegImage_t
    OUTPUT_BGRI = 6,
    // maximum allowed value
    OUTPUT_NV12       = 7,
    OUTPUT_NV21       = 8,
    OUTPUT_FORMAT_MAX = 9
} outputFormat_t;

class Decoder
{
public:
    Decoder() = delete;

    Decoder(size_t               device_padding,
            size_t               host_padding,
            int                  device_id,
            int                  bath_size,
            int                  max_cpu_threads,
            size_t               max_image_size,
            const outputFormat_t format,
            bool                 use_default_stream);

    ~Decoder();

    int              get_device_id() const;
    int              get_batch_size() const;
    outputFormat_t   get_output_format() const;
    std::vector<int> get_image_size(const std::string& data);
    double           decode(const std::string& data, unsigned long long& addr);

    double batch_decode(const std::vector<std::string>& data_list, const std::vector<unsigned long long>& addr_list);

private:
    nvjpegDevAllocator_t    device_allocator;
    nvjpegPinnedAllocator_t pinned_allocator;
    nvjpegHandle_t          handle;
    nvjpegJpegState_t       state;
    outputFormat_t          output_format;
    nvjpegOutputFormat_t    output_format_internal;
    int                     device_id;
    int                     batch_size;
    int                     max_cpu_threads;
    size_t                  max_image_size;
    cudaStream_t            cuda_stream;
};

class Encoder
{
public:
    Encoder() = delete;

    Encoder(
            int                  device_id,
            bool                 use_default_stream);

    ~Encoder();

    int encode(py::array_t<unsigned char>& input,  const std::string& output, int width, int height, const std::string& srcFmt, const std::string& subSampling, int quality);

private:
    nvjpegDevAllocator_t    device_allocator;
    nvjpegHandle_t          handle;
    nvjpegEncoderState_t    state;
    int                     device_id;
    nvjpegEncoderParams_t encode_params;
    cudaStream_t            cuda_stream;

    nvjpegChromaSubsampling_t  transferToNVsampling(const std::string& Subsampling);
    unsigned int nvSamplingtoImageFormat(nvjpegChromaSubsampling_t Subsampling);
    int transferOutputfmtToFramefmt(const std::string&outputFmt, nvjpegOutputFormat_t&nvOutputFmt);
    bool is_packedformat(nvjpegOutputFormat_t format);
    int get_buffer_params(jpegEncParam* EncCfg, unsigned int* pWidths, unsigned int *pPitch, nvjpegChromaSubsampling_t subSampling);

    int EncodeOneYuv(const unsigned char*      inData,
                    int                        dataLength,
                     jpegEncParam*             EncCfg,
                     std::string               sOutputPath,
                     nvjpegChromaSubsampling_t subsampling,
                     nvjpegOutputFormat_t      inputFmt);

    int EncodeOneRgb(const unsigned char*   inData,
                     int                       dataLength,
                     jpegEncParam*             EncCfg,
                     std::string               sOutputPath,
                     nvjpegOutputFormat_t      inputFmt);

};
}  // namespace pyixjpeg
