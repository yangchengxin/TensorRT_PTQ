#pragma once
#ifndef CPPDLL_EXPORTS
#define CPPDLL_API __declspec(dllexport)
#else
#define CPPDLL_API __declspec(dllimport)
#endif

#include <iostream>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <math.h>
#include <fstream>
#include <vector>
#include <memory>
#include <functional>
#include <opencv2/opencv.hpp>
#include <opencv_cuda/cudaarithm.hpp>
#include <opencv_cuda/cudaimgproc.hpp>
#include <opencv_cuda/core/cuda.hpp>
#include <opencv_cuda/cudawarping.hpp>
#include <opencv_cuda/dnn.hpp>
#include <assert.h>

using namespace std;
using namespace cv;
using namespace nvinfer1;


extern "C" CPPDLL_API int onnxToTRTModel(const char* onnx_path, const char* engine_path, cv::String calib_folder, bool INT8, bool FP16);
