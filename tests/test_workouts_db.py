import pytest

import workouts


def test_foreign_keys_enabled_and_history_preserved():
    workouts.init_db()
    user_id = 555
    workout_id = workouts.add_workout_template(user_id, "Тест")
    ex_id = workouts.add_exercise_to_workout(workout_id, "Жим", 3, "8-12", None)
    logged_id = workouts.start_logged_workout(user_id, workout_id)
    set_id = workouts.add_logged_set(logged_id, ex_id, 1, 50.0, 10)

    # ON DELETE CASCADE должен удалить упражнения шаблона
    workouts.delete_workout_template(workout_id, user_id)
    assert workouts.get_exercises_for_workout(workout_id) == []

    # История подходов сохраняется: workout_id обнуляется, имя упражнения остаётся
    with workouts.get_db_connection() as conn:
        lw = conn.execute(
            "SELECT workout_id FROM logged_workouts WHERE logged_workout_id = ?", (logged_id,)
        ).fetchone()
        assert lw is not None and lw["workout_id"] is None
        ls = conn.execute(
            "SELECT exercise_id, exercise_name, weight FROM logged_sets WHERE logged_set_id = ?", (set_id,)
        ).fetchone()
        assert ls["exercise_id"] is None
        assert ls["exercise_name"] == "Жим"
        assert ls["weight"] == 50.0

    summary = workouts.get_all_logged_sets_for_workout(logged_id)
    assert len(summary) == 1
    assert summary[0]["exercise_name"] == "Жим"


def test_delete_exercise_keeps_set_name():
    workouts.init_db()
    user_id = 777
    workout_id = workouts.add_workout_template(user_id, "W")
    ex_id = workouts.add_exercise_to_workout(workout_id, "Присед", 3, "5", None)
    logged_id = workouts.start_logged_workout(user_id, workout_id)
    workouts.add_logged_set(logged_id, ex_id, 1, 100.0, 5)
    workouts.delete_exercise(ex_id)
    sets = workouts.get_all_logged_sets_for_workout(logged_id)
    assert sets[0]["exercise_name"] == "Присед"
    assert sets[0]["exercise_id"] is None
