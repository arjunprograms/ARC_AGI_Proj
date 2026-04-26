import json
import os.path

import numpy as np

from ArcData import ArcData
from ArcProblem import ArcProblem
from ArcSet import ArcSet
from ArcAgent import ArcAgent

def run_training_data(agent: ArcAgent, arc_problems: list[ArcProblem]) -> dict[ArcProblem, tuple[bool, list]]:
    """
    Run each training problem with the test output included so the agent can
    test if they are getting the correct response.
    """
    train_ans_dict: dict[ArcProblem, tuple[bool, list]] = dict()
    for trn_problem in arc_problems:
        preds: list[np.ndarray] = agent.make_predictions(trn_problem)
        correct = False

        if len(preds) <= 3:
            for prediction in preds:
                answer = trn_problem.test_set().get_output_data().data()
                correct = np.array_equal(answer, prediction)
                if correct: break

        # # store the problem_set and whether it was correctly solved
        train_ans_dict[trn_problem] = (correct, preds)

    return train_ans_dict

def load_arc_problems(path: str, problem_data: list[str]) -> list[ArcProblem]:
    problems: list[ArcProblem] = list()
    for problem_name in problem_data:
        with open(os.path.join(path, problem_name)) as p:
            flat_data: dict[str, dict] = json.load(p)
            # convert the data into ArcData (i.e. numpy.ndarray data)
            trn_data: list[ArcSet] = list()
            for dt in flat_data['train']:
                d_input = ArcData(np.array(dt['input']))
                d_output = ArcData(np.array(dt['output']))
                trn_set: ArcSet = ArcSet(arc_input=d_input, arc_output=d_output)
                trn_data.append(trn_set)

            tst_data: list[ArcSet] = list()
            for tst in flat_data['test']:
                t_input = ArcData(np.array(tst['input']))
                t_output = ArcData(np.array(tst['output']))
                tst_set: ArcSet = ArcSet(arc_input=t_input, arc_output=t_output)
                tst_data.append(tst_set)

            arc_problem = ArcProblem(problem_name[:-5], trn_data, tst_data[0])

            # # there should only be one test in the test data
            problems.append(arc_problem)

    return problems


if __name__ == "__main__":

    arc_agent: ArcAgent = ArcAgent()

    with open("Debug_All_Log.txt", "w", encoding="utf-8") as log:
        total_passed = 0
        total_failed = 0

        for milestone in ["B", "C", "D"]:
            milestone_path = os.path.join("Milestones", milestone)
            milestone_data: list[str] = os.listdir(milestone_path)
            arc_milestone_problems: list[ArcProblem] = load_arc_problems(milestone_path, milestone_data)

            passed = 0
            failed = 0

            log.write(f"\n\n================ MILESTONE {milestone} ================\n")

            for problem in arc_milestone_problems:
                preds = arc_agent.make_predictions(problem)
                answer = problem.test_set().get_output_data().data()

                correct = any(np.array_equal(answer, p) for p in preds[:3])
                if correct:
                    passed += 1
                    total_passed += 1
                else:
                    failed += 1
                    total_failed += 1

                log.write(f"\n--- {milestone}/{problem.problem_name()} ---\n")
                log.write(f"Correct: {correct}\n")
                log.write(f"Answer shape: {answer.shape}\n")
                log.write(f"Num predictions: {len(preds)}\n")

                for i, pred in enumerate(preds[:3], 1):
                    log.write(f"\nPrediction {i} shape: {pred.shape}\n")
                    log.write(f"Prediction {i} exact: {np.array_equal(answer, pred)}\n")

                    if pred.shape == answer.shape:
                        match = float(np.mean(pred == answer))
                        log.write(f"Prediction {i} pixel match: {match:.4f}\n")
                    else:
                        log.write("Prediction shape mismatch\n")

                    log.write(f"Prediction {i}:\n{pred.tolist()}\n")

                if not correct:
                    log.write("\nTRAINING EXAMPLES:\n")
                    for j, train_set in enumerate(problem.training_set()):
                        xin = train_set.get_input_data().data()
                        yout = train_set.get_output_data().data()
                        log.write(f"\nTrain {j} input shape: {xin.shape}\n")
                        log.write(f"{xin.tolist()}\n")
                        log.write(f"Train {j} output shape: {yout.shape}\n")
                        log.write(f"{yout.tolist()}\n")

                    test_in = problem.test_set().get_input_data().data()
                    log.write(f"\nTest input shape: {test_in.shape}\n")
                    log.write(f"{test_in.tolist()}\n")
                    log.write(f"\nCorrect answer:\n{answer.tolist()}\n")

            print(f"Milestone {milestone}: Passed {passed}, Failed {failed}")
            log.write(f"\nSUMMARY {milestone}: Passed {passed}, Failed {failed}\n")

        print(f"\nTOTAL: Passed {total_passed}, Failed {total_failed}")
        log.write(f"\nTOTAL: Passed {total_passed}, Failed {total_failed}\n")