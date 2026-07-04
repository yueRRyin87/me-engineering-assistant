import pandas as pd
import pytest

from me_assistant.mlflow_model import MEEngineeringAssistantModel


@pytest.mark.parametrize(
    "model_input",
    [
        pd.DataFrame({"other": ["value"]}),
        {},
        {"query": ""},
        {"query": ["valid", None]},
    ],
)
def test_predict_rejects_invalid_input(model_input):
    model = MEEngineeringAssistantModel()

    with pytest.raises(ValueError):
        model.predict(None, model_input)
