import  torch

a = torch.tensor([1,2,3],
             dtype=torch.float32,
             device="cuda")
print(str(a))
a_str = " ".join(f"{x:.1f}" for x in a.tolist())
print(f"[{a_str}]")
