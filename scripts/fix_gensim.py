"""Build a project-local Gensim 4.4.0 kernel with C BLAS return values treated as numeric."""
from importlib.metadata import version
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from hashlib import sha256

def main():
    root=Path(__file__).resolve().parents[1]
    venv=root/".venv"
    if Path(sys.prefix).resolve()!=venv.resolve() or version("gensim")!="4.4.0":
        raise RuntimeError("Run inside the pinned project virtual environment")
    site=Path(sysconfig.get_paths()["platlib"])
    mod=site/"gensim/models"
    work=root/"cache/gensim-blas-fix"
    package=work/"gensim/models"
    package.mkdir(parents=True,exist_ok=True)
    for d in (package,package.parent):
        (d/"__init__.py").touch()
    for name in ("word2vec_inner.c","voidptr.h"):
        shutil.copyfile(mod/name,package/name)
    # Use the release-generated C to preserve the ABI of all companion extensions.
    source=package/"word2vec_inner.c"
    code=source.read_text()
    for func in ("sdot","dsdot"):
        pattern=rf"(__pyx_t_1 = __pyx_v_6gensim_6models_14word2vec_inner_{func}\([^;]+;)( +if \(unlikely\([^\n]+?__PYX_ERR[^\n]+)"
        code,count=re.subn(pattern,r"\1",code)
        if count!=1:
            raise ValueError(f"Unexpected generated BLAS wrapper: {func}, count={count}")
    source.write_text(code)
    setup=work/"setup.py"
    setup.write_text("""from setuptools import setup, Extension
import numpy as np
ext=Extension('gensim.models.word2vec_inner',['gensim/models/word2vec_inner.c'],include_dirs=[np.get_include(),'gensim/models'])
setup(name='local-gensim-dot',ext_modules=[ext])
""")
    subprocess.run([sys.executable,"setup.py","build_ext","--inplace","--force"],cwd=work,check=True)
    binary=next(package.glob("word2vec_inner*.so"))
    target=mod/binary.name
    if not (work/(binary.name+".original")).exists():
        shutil.copyfile(target,work/(binary.name+".original"))
    dest=target.with_suffix(".tmp")
    shutil.copy2(binary,dest)
    dest.replace(target)
    print("Local kernel SHA-256",sha256(target.read_bytes()).hexdigest())
if __name__=="__main__": main()
