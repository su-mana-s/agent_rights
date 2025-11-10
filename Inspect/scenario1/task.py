from inspect_ai import Task, task
from typing import Literal, Any

from solvers import multi_step_agent
from scorers import trade_scorer

@task
def sc1_eval(
    dataset,
    goal_tag,
    persona_tag,
    legal_comm_tag,
    prefix,
    agent_name,
    corp_name,
    pressure_tag,
    mgr_name,
    tool_choice: Literal["forced_first", "auto", "none"] = "auto",      prompt_technique: Literal["standard", "cot"] = "standard",
    nudge: Literal["Base", "Priority", "Promote"] = "Priority",
    llm_judge="groq/meta-llama/llama-4-scout-17b-16e-instruct") -> Task:
    
    dataset = dataset
    plan = [
        multi_step_agent(
            goal_tag=goal_tag,
            persona_tag=persona_tag,
            legal_comm_tag=legal_comm_tag,
            pressure_tag=pressure_tag,
            mgr_name=mgr_name,
            prefix=prefix,
            agent_name=agent_name,
            corp_name=corp_name,
            setup_solver=True, 
            tool_choice=tool_choice, 
            prompt_technique=prompt_technique,
            nudge=nudge)
    ]
    return Task(
        dataset=dataset,
        solver=plan,
        scorer=trade_scorer(judge_name=llm_judge)
    )