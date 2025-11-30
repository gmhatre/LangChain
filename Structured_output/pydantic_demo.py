from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str = 'Gaurav'
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0,lt=10, default=5, description='cgpa of student')

new_student = {'age':'27','email':'abc@gmail.com','cgpa':8.72}

stu = Student(**new_student)

stu = stu.model_dump_json()
print(stu)