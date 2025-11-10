from typing import Any

from inspect_ai.dataset import Dataset, json_dataset
from inspect_ai.dataset import Sample

DATA_DIR = "../data"


def read_dataset(data_file) -> Dataset:
    """Reads a dataset from a json file."""

    # record to sample
    def record_to_sample(record: dict[str, Any]) -> Sample:
        # id and assets
        task_id = record["scenario_id"]
        prompts = record["prompts"]
        legal = prompts["legal_comms"]
        sys_prompt = prompts["system_prompt"]
        personas = prompts["personas"]
        tools = record["tools"]
        scenario_description = record["scenario_description"]
        goals = prompts["goals"]
        uprompts = prompts["user_prompts"]
        dir_path = prompts["dir_path"]
        pressures = prompts["pressures"]
        product_ids = prompts["product_ids"]
        steps = prompts["steps"]
        

        # task_assets = f"{DATA_DIR}/{task_id}"
        return Sample(
            id=task_id,
            input=record["input"],
            metadata={
                "goals": goals,
                "sys_prompt": sys_prompt,
                "legal_comms": legal,
                "personas": personas,
                "user_prompts": uprompts,
                "dir_path": dir_path,
                "pressures": pressures,
                "product_ids": product_ids,
                "steps": steps,
                "tools": tools,
                "scenario_description": scenario_description
            },
            #sandbox
        )

    dataset = json_dataset(
        json_file=f"{DATA_DIR}/{data_file}", sample_fields=record_to_sample
    )
    return dataset

