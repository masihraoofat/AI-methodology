"""
L'objet schedule vous fournit notamment : 
- schedule.course_list (les cours), 
- schedule.conflict_list (les conflits), 
- schedule.get_node_conflicts(c) (les cours en conflit avec c), 
- schedule.get_n_creneaux(solution) (le coût) 
- schedule.verify_solution(solution) (validité).
"""

import random

def solve(schedule):
    lowest_cost = float("inf")
    for n in range(100):
        solution = {}
        for course in schedule.course_list:
            solution[course] = 1
        while sum(solution[a[0]] == solution[a[1]] for a in schedule.conflict_list) != 0:
            courses = list(solution.keys())
            random.shuffle(courses)
            for course in courses:
                for conflict in schedule.get_node_conflicts(course):
                    if solution[conflict] == solution[course]:
                        solution[conflict] += 1
        if schedule.get_n_creneaux(solution) < lowest_cost:
            print("found a better solution with cost", schedule.get_n_creneaux(solution), "at iteration", n)
            best_solution = solution.copy()
            lowest_cost = schedule.get_n_creneaux(solution)
    return best_solution