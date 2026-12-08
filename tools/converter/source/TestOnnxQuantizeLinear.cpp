//
//  TestOnnxQuantizeLinear.cpp
//  MNNConverter
//
//  Regression test for dynamic QuantizeLinear scale/zero_point lowering.
//

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <MNN/Interpreter.hpp>
#include "MNN_generated.h"
#include "cli.hpp"
#include "onnx.pb.h"

static void addTensorShape(onnx::ValueInfoProto* valueInfo, const std::string& name,
                           const std::vector<int>& dims, onnx::TensorProto_DataType type) {
    valueInfo->set_name(name);
    auto* tensorType = valueInfo->mutable_type()->mutable_tensor_type();
    tensorType->set_elem_type(type);
    auto* shape = tensorType->mutable_shape();
    for (int dim : dims) {
        shape->add_dim()->set_dim_value(dim);
    }
}

static bool writeModel(const onnx::ModelProto& model, const std::string& fileName) {
    std::ofstream output(fileName, std::ios::binary | std::ios::trunc);
    return model.SerializeToOstream(&output);
}

static onnx::ModelProto makeQuantizeModel(const std::vector<int>& xShape,
                                          const std::vector<int>& paramShape,
                                          bool hasZero, bool int8Zero, bool perAxis) {
    onnx::ModelProto model;
    model.set_ir_version(8);
    model.mutable_opset_import()->Add()->set_version(13);
    auto* graph = model.mutable_graph();
    graph->set_name("QuantizeLinearDynamic");

    auto outType = int8Zero ? onnx::TensorProto_DataType_INT8 : onnx::TensorProto_DataType_UINT8;
    addTensorShape(graph->add_input(), "X", xShape, onnx::TensorProto_DataType_FLOAT);
    addTensorShape(graph->add_input(), "S", paramShape, onnx::TensorProto_DataType_FLOAT);
    if (hasZero) {
        addTensorShape(graph->add_input(), "Z", paramShape, outType);
    }
    addTensorShape(graph->add_output(), "Y", xShape, outType);

    auto* node = graph->add_node();
    node->set_op_type("QuantizeLinear");
    node->add_input("X");
    node->add_input("S");
    if (hasZero) {
        node->add_input("Z");
    }
    node->add_output("Y");
    if (perAxis) {
        auto* axis = node->add_attribute();
        axis->set_name("axis");
        axis->set_i(1);
    }
    return model;
}

enum class InputKind { FLOAT, UINT8, INT8 };

struct TestInput {
    std::string name;
    InputKind kind;
    std::vector<float> floats;
    std::vector<int> ints;
};

static bool runModel(const std::string& modelPath, const std::vector<TestInput>& inputs,
                     const std::vector<int>& expected, InputKind outKind) {
    std::unique_ptr<MNN::Interpreter> net(MNN::Interpreter::createFromFile(modelPath.c_str()));
    if (!net) {
        std::fprintf(stderr, "load failed: %s\n", modelPath.c_str());
        return false;
    }
    MNN::ScheduleConfig config;
    config.type = MNN_FORWARD_CPU;
    config.numThread = 1;
    auto session = net->createSession(config);
    if (!session) {
        std::fprintf(stderr, "create session failed: %s\n", modelPath.c_str());
        return false;
    }
    for (const auto& input : inputs) {
        auto* tensor = net->getSessionInput(session, input.name.c_str());
        if (!tensor) {
            std::fprintf(stderr, "missing input: %s\n", input.name.c_str());
            return false;
        }
        MNN::Tensor host(tensor, tensor->getDimensionType());
        if (input.kind == InputKind::FLOAT) {
            if (tensor->getType().code != halide_type_float ||
                tensor->elementSize() != (int)input.floats.size()) {
                std::fprintf(stderr, "input type/size mismatch: %s\n", input.name.c_str());
                return false;
            }
            ::memcpy(host.host<float>(), input.floats.data(), input.floats.size() * sizeof(float));
        } else if (input.kind == InputKind::UINT8) {
            if (tensor->getType().code != halide_type_uint ||
                tensor->elementSize() != (int)input.ints.size()) {
                std::fprintf(stderr, "input type/size mismatch: %s\n", input.name.c_str());
                return false;
            }
            for (int i = 0; i < (int)input.ints.size(); ++i) {
                host.host<uint8_t>()[i] = static_cast<uint8_t>(input.ints[i]);
            }
        } else {
            if (tensor->getType().code != halide_type_int ||
                tensor->elementSize() != (int)input.ints.size()) {
                std::fprintf(stderr, "input type/size mismatch: %s\n", input.name.c_str());
                return false;
            }
            for (int i = 0; i < (int)input.ints.size(); ++i) {
                host.host<int8_t>()[i] = static_cast<int8_t>(input.ints[i]);
            }
        }
        tensor->copyFromHostTensor(&host);
    }
    if (net->runSession(session) != MNN::NO_ERROR) {
        std::fprintf(stderr, "run failed: %s\n", modelPath.c_str());
        return false;
    }
    auto* output = net->getSessionOutput(session, "Y");
    if (!output) {
        std::fprintf(stderr, "missing output Y: %s\n", modelPath.c_str());
        return false;
    }
    if (outKind == InputKind::UINT8 && output->getType().code != halide_type_uint) {
        std::fprintf(stderr, "output type mismatch: expect uint8\n");
        return false;
    }
    if (outKind == InputKind::INT8 && output->getType().code != halide_type_int) {
        std::fprintf(stderr, "output type mismatch: expect int8\n");
        return false;
    }
    MNN::Tensor hostOutput(output, output->getDimensionType());
    output->copyToHostTensor(&hostOutput);
    if (hostOutput.elementSize() != (int)expected.size()) {
        std::fprintf(stderr, "output size mismatch: expect %zu, got %d\n", expected.size(),
                     hostOutput.elementSize());
        return false;
    }
    for (int i = 0; i < (int)expected.size(); ++i) {
        int got = 0;
        if (outKind == InputKind::UINT8) {
            got = static_cast<int>(hostOutput.host<uint8_t>()[i]);
        } else {
            got = static_cast<int>(hostOutput.host<int8_t>()[i]);
        }
        if (got != expected[i]) {
            std::fprintf(stderr, "mismatch at %d: expect %d, got %d\n", i, expected[i], got);
            return false;
        }
    }
    return true;
}

static bool convertOnnx(const std::string& onnxModel, const std::string& mnnModel) {
    modelConfig config;
    config.model = modelConfig::ONNX;
    config.modelFile = onnxModel;
    config.MNNModel = mnnModel;
    config.keepInputFormat = true;
    return MNN::Cli::convertModel(config);
}

static bool testScalar() {
    const std::string onnx = "/tmp/mnn_quantize_linear_scalar.onnx";
    const std::string mnn = "/tmp/mnn_quantize_linear_scalar.mnn";
    auto model = makeQuantizeModel({4}, {}, true, false, false);
    bool ok = writeModel(model, onnx) && convertOnnx(onnx, mnn);
    if (ok) {
        std::vector<TestInput> inputs = {
            {"X", InputKind::FLOAT, {1.0f, -1.5f, 3.0f, -4.0f}, {}},
            {"S", InputKind::FLOAT, {4.0f / 255.0f}, {}},
            {"Z", InputKind::UINT8, {}, {128}},
        };
        ok = runModel(mnn, inputs, {192, 32, 255, 0}, InputKind::UINT8);
    }
    ::remove(onnx.c_str());
    ::remove(mnn.c_str());
    return ok;
}

static bool testPerAxis4D() {
    const std::string onnx = "/tmp/mnn_quantize_linear_axis4d.onnx";
    const std::string mnn = "/tmp/mnn_quantize_linear_axis4d.mnn";
    auto model = makeQuantizeModel({1, 3, 2, 2}, {3}, true, false, true);
    bool ok = writeModel(model, onnx) && convertOnnx(onnx, mnn);
    if (ok) {
        std::vector<TestInput> inputs = {
            {"X", InputKind::FLOAT, {1, 2, 3, 4, -1, -2, -3, -4, 0.5f, 1.5f, 2.5f, 3.5f}, {}},
            {"S", InputKind::FLOAT, {0.1f, 0.2f, 0.3f}, {}},
            {"Z", InputKind::UINT8, {}, {128, 128, 128}},
        };
        ok = runModel(mnn, inputs,
                      {138, 148, 158, 168, 123, 118, 113, 108, 130, 133, 136, 140},
                      InputKind::UINT8);
    }
    ::remove(onnx.c_str());
    ::remove(mnn.c_str());
    return ok;
}

static bool testNoZeroPoint() {
    const std::string onnx = "/tmp/mnn_quantize_linear_nozp.onnx";
    const std::string mnn = "/tmp/mnn_quantize_linear_nozp.mnn";
    auto model = makeQuantizeModel({4}, {}, false, false, false);
    bool ok = writeModel(model, onnx) && convertOnnx(onnx, mnn);
    if (ok) {
        std::vector<TestInput> inputs = {
            {"X", InputKind::FLOAT, {1.0f, -1.5f, 3.0f, -4.0f}, {}},
            {"S", InputKind::FLOAT, {4.0f / 255.0f}, {}},
        };
        ok = runModel(mnn, inputs, {64, 0, 191, 0}, InputKind::UINT8);
    }
    ::remove(onnx.c_str());
    ::remove(mnn.c_str());
    return ok;
}

static bool testInt8() {
    const std::string onnx = "/tmp/mnn_quantize_linear_int8.onnx";
    const std::string mnn = "/tmp/mnn_quantize_linear_int8.mnn";
    auto model = makeQuantizeModel({4}, {}, true, true, false);
    bool ok = writeModel(model, onnx) && convertOnnx(onnx, mnn);
    if (ok) {
        std::vector<TestInput> inputs = {
            {"X", InputKind::FLOAT, {1.0f, -1.5f, 3.0f, -4.0f}, {}},
            {"S", InputKind::FLOAT, {4.0f / 255.0f}, {}},
            {"Z", InputKind::INT8, {}, {0}},
        };
        ok = runModel(mnn, inputs, {64, -96, 127, -128}, InputKind::INT8);
    }
    ::remove(onnx.c_str());
    ::remove(mnn.c_str());
    return ok;
}

int main() {
    bool ok = true;
    ok = testScalar() && ok;
    ok = testPerAxis4D() && ok;
    ok = testNoZeroPoint() && ok;
    ok = testInt8() && ok;
    if (!ok) {
        std::fprintf(stderr, "TestOnnxQuantizeLinear FAIL\n");
        return 1;
    }
    std::printf("TestOnnxQuantizeLinear PASS\n");
    return 0;
}
