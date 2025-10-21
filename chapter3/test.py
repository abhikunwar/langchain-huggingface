from enum import Enum

class Priority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    URGENT = 4

# You can compare and sort based on the numeric values
tasks = [Priority.HIGH, Priority.LOW, Priority.URGENT, Priority.MEDIUM]

print("&&&",tasks)
sorted_tasks = sorted(tasks, key=lambda x: x.value)
print([task.name for task in sorted_tasks])  # [