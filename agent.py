import numpy as np

class Agent:
    def get_state(self, snake, food):
        head_x, head_y = snake.body[0]
        dir_x,  dir_y  = snake.direction

        # Where is the food relative to head?
        food_left  = food.position[0] < head_x
        food_right = food.position[0] > head_x
        food_up    = food.position[1] < head_y
        food_down  = food.position[1] > head_y

        # Is there danger one block ahead, left, right?
        def is_danger(dx, dy):
            nx, ny = head_x + dx, head_y + dy
            if not (0 <= nx < 640 and 0 <= ny < 480):
                return True
            if (nx, ny) in snake.body[1:]:
                return True
            return False

        danger_straight = is_danger(dir_x, dir_y)
        danger_left     = is_danger(dir_y, -dir_x)   # rotate left
        danger_right    = is_danger(-dir_y, dir_x)   # rotate right

        # Build state as a list of 0s and 1s
        state = [
            int(danger_straight),
            int(danger_left),
            int(danger_right),
            int(food_left),
            int(food_right),
            int(food_up),
            int(food_down),
        ]

        return np.array(state, dtype=float)
