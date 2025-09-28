#include "int8.h"

int main()
{
	cv::String calib_path;
	string onnx_path;
	string engine_path;
	int model_case;
	bool INT8 = false;
	bool FP16 = false;
	cout << "请指定你想生成的模型：（输入'1'->int8模型，输入'2'->fp16模型, 输入'3'->fp32模型）：" << endl;
	cin >> model_case;
	cout << endl;
	switch (model_case)
	{
	case 1:
		INT8 = true;
		FP16 = false;
		cout << "请指定你的校准数据集的路径：" << endl;
		cin >> calib_path;
		cout << endl;
		cout << "请指定你的onnx模型路径：" << endl;
		cin >> onnx_path;
		cout << endl;
		cout << "请指定你的engine模型保存路径：" << endl;
		cin >> engine_path;
		break;

	case 2:
		INT8 = false;
		FP16 = true;
		cout << "请指定你的onnx模型路径：" << endl;
		cin >> onnx_path;
		cout << endl;
		cout << "请指定你的engine模型保存路径：" << endl;
		cin >> engine_path;
		break;
	case 3:
		INT8 = false;
		FP16 = false;
		cout << "请指定你的onnx模型路径：" << endl;
		cin >> onnx_path;
		cout << endl;
		cout << "请指定你的engine模型保存路径：" << endl;
		cin >> engine_path;
		break;
	}


	//将string->char*	
	char* onnx_path_ = (char*)onnx_path.c_str();
	char* engine_path_ = (char*)engine_path.c_str();

	onnxToTRTModel(onnx_path_, engine_path_, calib_path, INT8, FP16);
	cout << "模型导出完毕" << endl;
	system("pause");
	return 0;
}