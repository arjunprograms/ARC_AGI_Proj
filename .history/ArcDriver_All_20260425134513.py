import json
import os.path
import numpy as np

from ArcData import ArcData
from ArcProblem import ArcProblem
from ArcSet import ArcSet
from ArcAgent import ArcAgent



if __name__ == "__main__":

    arc_agent: ArcAgent = ArcAgent()
    all_results = {}

    for milestone in ["B", "C", "D"]:
        milestone_path = os.path.join("Milestones", milestone)
        milestone_data: list[str] = os.listdir(milestone_path)

        arc_milestone_problems: list[ArcProblem] = load_arc_problems(milestone_path, milestone_data)
        milestone_data_set = run_training_data(arc_agent, arc_milestone_problems)

        passed = sum(1 for v in milestone_data_set.values() if v[0])
        failed = len(milestone_data_set) - passed

        print(f"Milestone {milestone}: Passed {passed}, Failed {failed}")

        for problem, result in milestone_data_set.items():
            all_results[f"{milestone}/{problem.problem_name()}"] = (problem, result)

    with open("Milestone_All_Results.csv", "w") as milestone_file:
        milestone_file.write("Problem Name, Correct, Correct Answer, Prediction 1, Prediction 2, Prediction 3\n")

        for full_name, (m_answer_set, result) in all_results.items():
            m_correct, predictions = result
            m_cor_ans = m_answer_set.test_set().get_output_data().data().tolist()

            milestone_file.write(f'{full_name},{m_correct},"{m_cor_ans}",')

            if len(predictions) == 0:
                milestone_file.write("empty\n")
                continue

            for idx, pred in enumerate(predictions, 1):
                if idx == len(predictions):
                    milestone_file.write(f'"{pred.tolist()}"\n')
                else:
                    milestone_file.write(f'"{pred.tolist()}",')