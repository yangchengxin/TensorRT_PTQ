#pragma once
#include "int8.h"

#define checkRuntime(op) __check_cuda_runtime((op), #op, __FILE__, __LINE__)

bool __check_cuda_runtime(cudaError_t code, const char* op, const char* file, int line)
{
    if (code != cudaSuccess)
    {
        const char* err_name = cudaGetErrorName(code);
        const char* err_message = cudaGetErrorString(code);
        printf("runtime error %s:%d %s failed.\n code = %s, message = %s\n", file, line, op, err_name, err_message);
        return false;
    }
    return true;
};

auto preprocess = [](
    int current, int count, const std::vector<std::string>& files,
    nvinfer1::Dims dims, float* ptensor
    )
{
    printf("Preprocess %d / %d\n", count, current);
    int MIN_SIZE = 800;
    int MAX_SIZE = 1333;
    int INPUT_SIZE = 1344;
    // 标定所采用的数据预处理必须与推理时一样
    for (int i = 0; i < files.size(); ++i)
    {

        auto Src = cv::imread(files[i]);
        int width = Src.cols;
        int height = Src.rows;
        float newh, neww, scale;
        //printf("%d, %d\t", width, height);
        float size_ = float(MIN_SIZE) * 1.0;
        float pre_scale_ = size_ / min(width, height);
        //cout << "pre_scale_" << pre_scale_ << endl;
        if (height < width) {
            newh = size_;
            neww = pre_scale_ * width;
        }
        else {
            newh = pre_scale_ * height;
            neww = size_;
        }
        if (max(newh, neww) > float(MAX_SIZE)) {
            pre_scale_ = float(MAX_SIZE) * 1.0 / max(newh, neww);
            newh = newh * pre_scale_;
            neww = neww * pre_scale_;
        }
        neww = int(neww + 0.5);
        newh = int(newh + 0.5);
        scale = max(newh / height, neww / width);

        //cv::Mat roi_image;
        cv::Size roi_dsize = cv::Size(neww, newh);
        //需要重新创建一个gpumat，不然会报错
        cv::cuda::GpuMat Src_;
        //Src.download(roi_image);
        cv::cuda::resize(Src, Src_, roi_dsize, 0, 0, INTER_LINEAR);

        //创建pad
        cv::cuda::GpuMat Pad(cv::Size(INPUT_SIZE, INPUT_SIZE), CV_8UC3, cv::Scalar(104, 116, 124));
        cv::Rect roi(0, 0, neww, newh);
        cv::cuda::GpuMat roi_region = Pad(roi);
        Src_.copyTo(roi_region);
        cv::cuda::GpuMat Pad_out;
        Pad.convertTo(Pad_out, CV_32F);

        int input_cols = Pad_out.cols;
        int input_rows = Pad_out.rows;
        int input_channels = Pad_out.channels();

        vector<cv::cuda::GpuMat> chw;
        for (int ii = 0; ii < 3; ii++)
        {
            chw.emplace_back(cv::cuda::GpuMat(cv::Size(input_cols, input_rows), CV_32FC1, ptensor + ii * input_cols * input_rows));
        }
        cv::cuda::split(Pad_out, chw);
    }
};


// int8熵校准器：用于评估量化前后的分布改变
class Int8MINMAXCalibrator : public nvinfer1::IInt8MinMaxCalibrator
{
public:

    Int8MINMAXCalibrator(const vector<cv::String>& imagefiles, nvinfer1::Dims dims) {

        //assert(preprocess != nullptr);
        this->dims_ = dims;
        this->allimgs_ = imagefiles;
        //this->preprocess_1 = preprocess;
        this->fromCalibratorData_ = false;
        files_.resize(dims.d[0]);
    }

    // 这个构造函数，是允许从缓存数据中加载标定结果，这样不用重新读取图像处理
    Int8MINMAXCalibrator(const vector<uint8_t>& minmaxCalibratorData, nvinfer1::Dims dims) {

        //assert(preprocess != nullptr);
        this->dims_ = dims;
        this->minmaxCalibratorData_ = minmaxCalibratorData;
        //this->preprocess_1 = preprocess;
        this->fromCalibratorData_ = true;
        files_.resize(dims.d[0]);
    }

    virtual ~Int8MINMAXCalibrator() {
        if (tensor_host_ != nullptr) {
            checkRuntime(cudaFreeHost(tensor_host_));
            checkRuntime(cudaFree(tensor_device_));
            tensor_host_ = nullptr;
            tensor_device_ = nullptr;
        }
    }

    // 想要按照多少的batch进行标定
    int getBatchSize() const noexcept {
        return dims_.d[0];
    }

    bool next() {
        int batch_size = dims_.d[0];
        if (cursor_ + batch_size > allimgs_.size())
            return false;

        for (int i = 0; i < batch_size; ++i)
            files_[i] = allimgs_[cursor_++];

        if (tensor_host_ == nullptr) {
            size_t volumn = 1;
            for (int i = 0; i < dims_.nbDims; ++i)
                volumn *= dims_.d[i];

            bytes_ = volumn * sizeof(float);
            checkRuntime(cudaMallocHost(&tensor_host_, bytes_));
            checkRuntime(cudaMalloc(&tensor_device_, bytes_));
        }

        preprocess_1(cursor_, allimgs_.size(), files_, dims_, tensor_host_);
        checkRuntime(cudaMemcpy(tensor_device_, tensor_host_, bytes_, cudaMemcpyHostToDevice));
        return true;
    }

    bool getBatch(void* bindings[], const char* names[], int nbBindings) noexcept {
        if (!next()) return false;
        bindings[0] = tensor_device_;
        return true;
    }

    const vector<uint8_t>& getEntropyCalibratorData() {
        return minmaxCalibratorData_;
    }

    const void* readCalibrationCache(size_t& length) noexcept {
        if (fromCalibratorData_) {
            length = this->minmaxCalibratorData_.size();
            return this->minmaxCalibratorData_.data();
        }

        length = 0;
        return nullptr;
    }

    virtual void writeCalibrationCache(const void* cache, size_t length) noexcept {
        minmaxCalibratorData_.assign((uint8_t*)cache, (uint8_t*)cache + length);
    }

private:
    void preprocess_1(int current, int count, const std::vector<std::string>& files,
        nvinfer1::Dims dims, float* ptensor);
    vector<string> allimgs_;
    size_t batchCudaSize_ = 0;
    int cursor_ = 0;
    size_t bytes_ = 0;
    nvinfer1::Dims dims_;
    vector<string> files_;
    float* tensor_host_ = nullptr;
    float* tensor_device_ = nullptr;
    vector<uint8_t> minmaxCalibratorData_;
    bool fromCalibratorData_ = false;
};

