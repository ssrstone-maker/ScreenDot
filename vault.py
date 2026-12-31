import ctypes as C
class UserError(Exception):pass

class Blob(C.Structure):
    _fields_=[('size',C.c_uint32),('data',C.c_void_p)]

def protect(data,decrypt=False):
    buffer=C.create_string_buffer(data)
    src=Blob(len(data),C.addressof(buffer))
    dst=Blob()
    library=C.WinDLL('crypt32',use_last_error=True)
    fun=library.CryptUnprotectData if decrypt else library.CryptProtectData
    try:
        if not fun(C.byref(src),None,None,None,None,1,C.byref(dst)):
            raise UserError('Windows 키 보호를 사용할 수 없습니다. 세션 전용 저장을 사용하거나 키를 다시 등록하세요.')
        return C.string_at(dst.data,dst.size)
    finally:
        C.memset(buffer,0,len(buffer))
        if dst.data:
            C.memset(dst.data,0,dst.size)
            C.windll.kernel32.LocalFree(C.c_void_p(dst.data))

