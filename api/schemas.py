from __future__ import annotations

from pydantic import BaseModel, Field


class ImageSize(BaseModel):
    width: int
    height: int


class GazeDataPoint(BaseModel):
    x: float
    y: float


class ImageGazeData(BaseModel):
    """单张图片的眼动数据。"""

    image_index: int = Field(..., alias="imageIndex", ge=0, description="基底图片索引")
    image_file: str = Field(..., alias="imageFile", description="基底图片文件名")
    image_size: ImageSize = Field(..., alias="imageSize", description="图片实际像素尺寸")
    display_size: ImageSize = Field(..., alias="displaySize", description="前端显示尺寸")
    total_gaze_points: int = Field(..., alias="totalGazePoints", description="总采样点数")
    valid_gaze_points: int = Field(..., alias="validGazePoints", description="有效采样点数")
    data_points: list[GazeDataPoint] = Field(
        ..., alias="dataPoints", min_length=1, description="眼动轨迹原始坐标点"
    )


class PredictRequest(BaseModel):
    """批量推理请求 —— 与前端 JSON 格式对齐。"""

    timestamp: str = Field(..., description="采集时间戳")
    images: list[ImageGazeData] = Field(..., min_length=1, description="多张图片的眼动数据")


# ── 响应模型 ──


class SinglePrediction(BaseModel):
    """单张图片的预测结果。"""

    image_index: int = Field(..., description="基底图片索引")
    image_id: str = Field(..., description="基底图片 ID（来自文件系统）")
    label: str = Field(..., description="预测类别 (ASD/TD)")
    probability: float = Field(..., description="ASD 概率")


class PredictResponse(BaseModel):
    """批量推理响应 —— 含逐图结果与聚合后的最终判定。

    final_label / final_probability 由所有图片的 logit 取均值后经 sigmoid 得到，
    等价于在 log-odds 空间取平均。
    """

    predictions: list[SinglePrediction] = Field(..., description="每张图片的独立预测结果")
    final_label: str = Field(..., description="聚合后的最终类别 (ASD/TD)")
    final_probability: float = Field(..., description="聚合后的 ASD 概率（所有图片 logit 均值 + sigmoid）")
