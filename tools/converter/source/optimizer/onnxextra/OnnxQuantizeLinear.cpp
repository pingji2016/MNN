//
//  OnnxQuantizeLinear.cpp
//  MNNConverter
//
//  Created by MNN on 2023/03/03.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <MNN/expr/Expr.hpp>
#include <MNN/expr/NeuralNetWorkOp.hpp>
#include "MNN_generated.h"
#include "OnnxExtraManager.hpp"

namespace MNN {
namespace Express {

static VARP _Float2Int8(VARP x, VARP scale, VARP zero) {
    int size = 1;
    if (scale->getInfo()->size > 1) {
        size = scale->getInfo()->size;
    }
    std::unique_ptr<OpT> op(new OpT);
    op->type = OpType_FloatToInt8;
    op->main.type = OpParameter_QuantizedFloatParam;
    op->main.value = new QuantizedFloatParamT;
    auto scalePtr = scale->readMap<float>();
    auto zeroPtr  = zero->readMap<float>();
    if (scalePtr == nullptr || zeroPtr == nullptr) {
        return nullptr;
    }
    op->main.AsQuantizedFloatParam()->tensorScale.resize(size);
    op->main.AsQuantizedFloatParam()->floatzeros.resize(size);
    ::memcpy(op->main.AsQuantizedFloatParam()->tensorScale.data(), scalePtr, size * sizeof(float));
    ::memcpy(op->main.AsQuantizedFloatParam()->floatzeros.data(), zeroPtr, size * sizeof(float));
    return Variable::create(Expr::create(op.get(), {x}));
}

// ONNX per-axis scale/zero_point is 1-D [C]; reshape it to [1,...,C,...,1]
// so that Express broadcasting follows the ONNX axis attribute.
static VARP _ReshapeQuantParam(VARP v, int rank, int axis) {
    if (v->getInfo() == nullptr) {
        return v;
    }
    const auto& dim = v->getInfo()->dim;
    if (dim.size() != 1 || dim[0] <= 1 || rank <= 1) {
        return v;
    }
    INTS shape(rank, 1);
    shape[axis] = dim[0];
    return _Reshape(v, shape);
}

// ONNX QuantizeLinear for non-constant scale/zero_point:
// y = clip(round(x / scale) + zero_point, qmin, qmax), then cast to output type.
static VARP _QuantizeLinearDynamic(VARP x, VARP scale, VARP zero, halide_type_t outType) {
    auto floatInput = _Cast<float>(x);
    auto floatScale = _Cast<float>(scale);
    auto floatZero  = _Cast<float>(zero);
    auto scaled     = _Multiply(floatInput, _Reciprocal(floatScale));
    auto rounded    = _Round(scaled);
    auto shifted    = _Add(rounded, floatZero);
    float minValue  = 0.f;
    float maxValue  = 255.f;
    if (outType.code == halide_type_int) {
        minValue = -128.f;
        maxValue = 127.f;
    }
    auto clipped = _Minimum(_Maximum(shifted, _Const(minValue)), _Const(maxValue));
    return _Cast(clipped, outType);
}

/* QuantizeLinear: quantize float x with runtime scale/zero_point; constant params keep the fused FloatToInt8 path. */
class OnnxQuantizeLinearTransform : public OnnxExtraManager::Transform {
public:
    virtual EXPRP onExecute(EXPRP expr) const override {
        auto op = expr->get();
        MNN_ASSERT(op->type() == OpType_Extra);
        auto inputs = expr->inputs();
        if (inputs.size() < 2) {
            MNN_ERROR("Onnx QuantizeLinear input error: inputs size<2\n");
            return nullptr;
        }
        auto input = inputs[0];
        auto scale = inputs[1];
        auto dataType = halide_type_int;
        // ONNX defaults to uint8 output when zero_point is omitted.
        halide_type_t outType = halide_type_of<uint8_t>();
        VARP zeropoint = _Const(0.f);
        auto offset = _Const(0.f);
        if (inputs.size() > 2) {
            zeropoint = _Cast<float>(inputs[2]);
            if (inputs[2]->getInfo()) {
                outType = inputs[2]->getInfo()->type;
                dataType = static_cast<halide_type_code_t>(outType.code);
            }
        }
        if (dataType == halide_type_uint) {
            offset = _Const(128.f);
        }
        VARP newvar;
        // Constant scale/zero_point keeps the fused FloatToInt8 path; otherwise lower to float ops.
        if (scale->readMap<float>() != nullptr && zeropoint->readMap<float>() != nullptr) {
            newvar = _Float2Int8(input, _Reciprocal(scale), zeropoint - offset);
        } else {
            int rank = 0;
            if (input->getInfo() != nullptr) {
                rank = input->getInfo()->dim.size();
            }
            int axis = 1;
            auto extra = op->main_as_Extra();
            if (extra != nullptr && extra->attr() != nullptr) {
                for (int i = 0; i < extra->attr()->size(); ++i) {
                    auto attr = extra->attr()->GetAs<Attribute>(i);
                    if (attr->key()->str() == "axis") {
                        axis = attr->i();
                        break;
                    }
                }
            }
            auto needReshape = [rank](VARP v) {
                if (rank <= 1 || v->getInfo() == nullptr) {
                    return false;
                }
                const auto& dim = v->getInfo()->dim;
                return dim.size() == 1 && dim[0] > 1;
            };
            VARP dynamicScale = scale;
            VARP dynamicZero  = zeropoint;
            if (needReshape(scale) || needReshape(zeropoint)) {
                if (axis < 0) {
                    axis += rank;
                }
                if (axis < 0 || axis >= rank) {
                    MNN_ERROR("QuantizeLinear axis %d is out of range for rank %d\n", axis, rank);
                    return nullptr;
                }
                dynamicScale = _ReshapeQuantParam(scale, rank, axis);
                dynamicZero  = _ReshapeQuantParam(zeropoint, rank, axis);
            }
            newvar = _QuantizeLinearDynamic(input, dynamicScale, dynamicZero, outType);
        }
        if (newvar == nullptr) {
            MNN_ERROR("QuantizeLinear conversion failed\n");
            return nullptr;
        }
        newvar->expr().first->setName(expr->name());
        return newvar->expr().first;
    }
};

static auto gRegister = []() {
    OnnxExtraManager::get()->insert("QuantizeLinear",
                                    std::shared_ptr<OnnxExtraManager::Transform>(new OnnxQuantizeLinearTransform));
    return true;
}();

} // namespace Express
} // namespace MNN
