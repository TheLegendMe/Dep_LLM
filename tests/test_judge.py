from edgevision.config import JudgeConfig
from edgevision.core.detector import Detection
from edgevision.pipeline.judge import judge


def det(x1=0, y1=0, x2=10, y2=10, score=0.9, class_id=0):
    return Detection(x1, y1, x2, y2, score, class_id)


def test_no_detection_is_ok():
    assert judge([], JudgeConfig()).verdict == "OK"


def test_any_defect_is_ng_by_default():
    result = judge([det()], JudgeConfig())
    assert result.verdict == "NG"
    assert len(result.defects) == 1


def test_class_filter_and_count_threshold():
    cfg = JudgeConfig(ng_classes=[1], max_defect_count=1)
    assert judge([det(class_id=0)], cfg).verdict == "OK"     # 不在缺陷类别内
    assert judge([det(class_id=1)], cfg).verdict == "OK"     # 1 个 <= 允许 1 个
    assert judge(
        [det(class_id=1), det(x1=50, x2=60, y2=20, class_id=1)], cfg
    ).verdict == "NG"


def test_min_area_filter():
    cfg = JudgeConfig(min_area=200.0)
    assert judge([det(x2=10, y2=10)], cfg).verdict == "OK"    # 面积 100 < 200
    assert judge([det(x2=20, y2=20)], cfg).verdict == "NG"
