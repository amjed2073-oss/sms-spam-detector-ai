import pytest
from spam_detector import explain, predict, train


@pytest.fixture(scope="module")
def trained():
    return train()


def test_obvious_scam(trained):
    message = "URGENT! You have won a $1000 prize. Call now to claim your free reward"
    assert predict(trained[0], message)[0] == "spam"
    assert explain(trained[0], message)


def test_normal_message(trained):
    assert predict(trained[0], "Are we still meeting for lunch today?")[0] == "ham"


def test_accuracy_on_unseen_data(trained):
    model, x_test, y_test = trained
    assert model.score(x_test, y_test) > 0.95
