import yaml
from DiffusionFreeGuidance.TrainCondition_unified import train_stage1, train_stage2
from DiffusionFreeGuidance.EvalCondition import evalLF_SR, evalLF_RR, evalLF_AR


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main(config_path="config.yaml"):
    modelConfig = load_config(config_path)

    if modelConfig["state"] == "train_stage1":
        train_stage1(modelConfig)
    elif modelConfig["state"] == "train_stage2":
        train_stage2(modelConfig)
    elif modelConfig["state"] == "eval_RR":
        evalLF_RR(modelConfig)
    elif modelConfig["state"] == "eval_SR":
        evalLF_SR(modelConfig)
    elif modelConfig["state"] == "eval_AR":
        evalLF_AR(modelConfig)
    else:
        raise NotImplementedError(f"Invalid state: {modelConfig['state']}")

if __name__ == '__main__':
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(config_path)
