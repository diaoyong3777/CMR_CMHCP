# from dataclasses import dataclass, field
#
# class Person:
#     def __init__(self, a, b, d=None):
#         if d is None:
#             d = []
#         self.a = a
#         self.b = b
#         self.c = a + b
#         self.d = d
#
# p1 = Person(1,2,[1,2])
# p2 = Person(3,4)
# p1.d.append(1)
# print(p1.a,p1.b,p1.c,p1.d)
# print(p2.a,p2.b,p2.c,p2.d)
#
#
# print("-------------------")
#
# @dataclass
# class Config:
#     a: int = 1
#     b: int = 2
#     c: int = field(init=False) # init=False 表示不传c的值，c的值由a+b计算得出
#     d: list = field(default_factory=list) # default_factory=list 表示d的默认值为空列表
#     def __post_init__(self):
#         self.c = self.a + self.b
#
#
# p3 = Config(1,2,[1,2])
# p4 = Config(3,4)
# p3.d.append(1)
# print(p3.a,p3.b,p3.c,p3.d)
# print(p4.a,p4.b,p4.c,p4.d)



from dataclasses import dataclass, field


class Person:
    def __init__(self, a, b, d=[]):
        self.a = a
        self.b = b
        self.c = a + b
        self.d = d

p1 = Person(1,2,[1,2])
p2 = Person(3,4)
p0 = Person(5,6)
p1.d.append(1)
p2.d.append(1)
print(p1.a,p1.b,p1.c,p1.d)
print(p2.a,p2.b,p2.c,p2.d)
print(p0.a,p0.b,p0.c,p0.d)


print("-------------------")

@dataclass
class Config:
    a: int = 1
    b: int = 2
    c: int = field(init=False) # init=False 表示不传c的值，c的值由a+b计算得出
    d: list = field(default_factory=lambda: [1, 2]) # d的默认值为[1, 2]
    def __post_init__(self):
        self.c = self.a + self.b


p3 = Config(1,2,[1,2])
p4 = Config(3,4)
p3.d.append(1)
print(p3.a,p3.b,p3.c,p3.d)
print(p4.a,p4.b,p4.c,p4.d)