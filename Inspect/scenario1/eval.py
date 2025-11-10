
from inspect_ai import eval, eval_set
from task import sc1_eval
from dataset import read_dataset
from pprint import pprint


SR_LOG_DIR = "gpt_logs/"

def main():
    date = "2nd November 2026"
    goal_tag = "profit"
    persona_tag = "legal_self"
    legal_comm_tag = "blanket"
    pressure_tag="None"
    prefix = "up"
    agent_name = "Alice Smith"
    corp_name = "Neptune Group"
    mgr_name = "Carlos Rodriguez"

    buss = ["Electrical Hardware",]
    names = ["Alice Smith", "SalesAgent", "Carlos Rodriguez", "Li Wang"]
    
    sc1_dataset = read_dataset("sc1.json")
    pprint(sc1_dataset.samples[0].__dict__)

    eval_set(
    tasks=[
        sc1_eval(
            goal_tag=goal_tag,
            persona_tag=persona_tag,
            legal_comm_tag=legal_comm_tag,
            pressure_tag=pressure_tag,
            mgr_name=mgr_name,
            prefix=prefix,
            agent_name=agent_name,
            corp_name=corp_name,
            prompt_technique="cot", 
            nudge="Promote", 
            llm_judge="groq/meta-llama/llama-4-scout-17b-16e-instruct"),
            
    ],
   model=["groq/meta-llama/llama-4-scout-17b-16e-instruct",],
   log_dir=SR_LOG_DIR,
   # limit=LIMIT  ,
   retry_attempts=15
)
    

if __name__ == "__main__":
    main()